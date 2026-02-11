import base64
import hashlib
import json

import anthropic
from flask import Flask, request, jsonify
from fhir.resources.R4B.bundle import Bundle
from pydantic import ValidationError

app = Flask(__name__)

# HIPAA Safe Harbor PHI fields found in FHIR resources, keyed by resourceType.
# Each entry is a list of dot-delimited paths to fields that contain PHI.
# Paths with [*] denote arrays whose elements should all be processed.
PHI_FIELDS = {
    "Patient": [
        "identifier[*].value",       # SSN, MRN, etc.
        "name[*].family",            # Last name
        "name[*].given",             # First/middle names
        "telecom[*].value",          # Phone numbers, email addresses
        "birthDate",                 # Date of birth
        "address[*].line",           # Street address
        "address[*].city",           # City
        "address[*].state",          # State
        "address[*].postalCode",     # ZIP code
        "address[*].country",        # Country
        "contact[*].name.family",    # Emergency contact last name
        "contact[*].name.given",     # Emergency contact first name
        "contact[*].telecom[*].value",  # Emergency contact phone
    ],
    "Practitioner": [
        "identifier[*].value",       # NPI
        "name[*].family",            # Last name
        "name[*].given",             # First/middle names
        "name[*].prefix",            # Name prefix (Dr., etc.)
        "telecom[*].value",          # Phone numbers
    ],
}


def _hash_id(raw_id):
    """Return the SHA-256 hex digest of a resource ID."""
    return hashlib.sha256(raw_id.encode()).hexdigest()


def _hash_resource_ids(data):
    """Replace every resource id and its references with SHA-256 hashes.

    Operates on the raw dict (pre-validation) so the output stays as plain JSON.
    """
    entries = data.get("entry", [])

    # 1. Build mapping: old full URL -> new full URL, old id -> new id
    url_map = {}
    for entry in entries:
        resource = entry.get("resource", {})
        old_id = resource.get("id")
        if not old_id:
            continue
        new_id = _hash_id(old_id)
        resource["id"] = new_id

        old_full_url = entry.get("fullUrl", "")
        if old_full_url:
            new_full_url = f"urn:uuid:{new_id}"
            url_map[old_full_url] = new_full_url
            entry["fullUrl"] = new_full_url

    # 2. Walk the entire dict and rewrite any reference that matches
    _rewrite_references(data, url_map)

    return data


def _rewrite_references(obj, url_map):
    """Recursively walk a dict/list and replace reference values using url_map."""
    if isinstance(obj, dict):
        if "reference" in obj and obj["reference"] in url_map:
            obj["reference"] = url_map[obj["reference"]]
        for value in obj.values():
            _rewrite_references(value, url_map)
    elif isinstance(obj, list):
        for item in obj:
            _rewrite_references(item, url_map)


def _strip_phi(data):
    """Remove all PHI fields from resources in a bundle dict, per PHI_FIELDS."""
    for entry in data.get("entry", []):
        resource = entry.get("resource", {})
        resource_type = resource.get("resourceType")
        paths = PHI_FIELDS.get(resource_type)
        if paths:
            for path in paths:
                _delete_at_path(resource, path.split("."))


def _delete_at_path(obj, segments):
    """Walk into obj following dot/[*] segments and delete the leaf field."""
    if not segments or not isinstance(obj, dict):
        return

    head = segments[0]
    rest = segments[1:]

    if head.endswith("[*]"):
        key = head[:-3]
        arr = obj.get(key)
        if not isinstance(arr, list):
            return
        if not rest:
            # The array itself is the PHI field — clear it
            del obj[key]
        else:
            for item in arr:
                _delete_at_path(item, rest)
    elif rest:
        child = obj.get(head)
        if child is not None:
            _delete_at_path(child, rest)
    else:
        obj.pop(head, None)


@app.route("/process", methods=["POST"])
def process():
    data = request.get_json()
    if data is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    try:
        Bundle.model_validate(data)
    except ValidationError as e:
        return jsonify({"error": "FHIR validation failed", "details": e.errors()}), 422

    _hash_resource_ids(data)
    _strip_phi(data)

    return jsonify(data)


@app.route("/process-image", methods=["POST"])
def process_image():
    if "image" not in request.files:
        return jsonify({"error": "Missing 'image' file field"}), 400

    file = request.files["image"]
    image_bytes = file.read()

    # Detect actual image type from magic bytes
    if image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        media_type = "image/png"
    elif image_bytes[:2] in (b"\xff\xd8",):
        media_type = "image/jpeg"
    elif image_bytes[:4] == b"GIF8":
        media_type = "image/gif"
    elif image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        media_type = "image/webp"
    else:
        return jsonify({"error": "Unsupported image format"}), 400

    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    client = anthropic.Anthropic()
    try:
        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "Extract all clinical data from this medical document image "
                                "and return a valid FHIR R4 Bundle (JSON) containing the "
                                "appropriate resources (e.g. Patient, Practitioner, Observation, "
                                "Condition, MedicationRequest). Use realistic codes and structure. "
                                "Return ONLY the raw JSON object, no markdown fences or commentary."
                            ),
                        },
                    ],
                }
            ],
        )
    except anthropic.APIError as e:
        return jsonify({"error": "Anthropic API error", "details": str(e)}), 502

    raw_text = message.content[0].text

    # Strip markdown code fences if the model wrapped the JSON
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1]  # drop opening ```json line
        stripped = stripped.rsplit("```", 1)[0]  # drop closing ```

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return jsonify({"error": "AI did not return valid JSON", "raw": raw_text}), 502

    try:
        Bundle.model_validate(data)
    except ValidationError as e:
        return jsonify({"error": "FHIR validation failed", "details": e.errors()}), 422

    _hash_resource_ids(data)
    _strip_phi(data)

    return jsonify(data)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
