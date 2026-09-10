import json
import zipfile
import os
import shutil


SOURCE_MODEL = "models/decoder.keras"
WORK_DIR = "models/decoder_fixed_package"
FIXED_MODEL = "models/decoder_fixed.keras"


print("=" * 60)
print("FIXING DECODER COMPATIBILITY")
print("=" * 60)


# ---------------------------------------------------------
# Clean previous temporary files
# ---------------------------------------------------------

if os.path.exists(WORK_DIR):
    shutil.rmtree(WORK_DIR)

if os.path.exists(FIXED_MODEL):
    os.remove(FIXED_MODEL)

os.makedirs(WORK_DIR)


# ---------------------------------------------------------
# Extract decoder
# ---------------------------------------------------------

print("\nExtracting decoder.keras...")

with zipfile.ZipFile(SOURCE_MODEL, "r") as z:
    z.extractall(WORK_DIR)

print("Extraction successful.")


# ---------------------------------------------------------
# Load config
# ---------------------------------------------------------

config_path = os.path.join(
    WORK_DIR,
    "config.json"
)

with open(
    config_path,
    "r",
    encoding="utf-8"
) as f:

    config = json.load(f)


# ---------------------------------------------------------
# Remove unsupported quantization_config
# ---------------------------------------------------------

removed = 0


def clean_config(obj):

    global removed

    if isinstance(obj, dict):

        if "quantization_config" in obj:

            if obj["quantization_config"] is None:

                del obj["quantization_config"]

                removed += 1

        for key in list(obj.keys()):

            obj[key] = clean_config(
                obj[key]
            )

    elif isinstance(obj, list):

        for i in range(len(obj)):

            obj[i] = clean_config(
                obj[i]
            )

    return obj


config = clean_config(config)


print(
    "\nRemoved quantization_config fields:",
    removed
)


# ---------------------------------------------------------
# Save modified config
# ---------------------------------------------------------

with open(
    config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )


print("Modified config saved.")


# ---------------------------------------------------------
# Create fixed .keras file
# ---------------------------------------------------------

print("\nCreating fixed decoder...")

with zipfile.ZipFile(
    FIXED_MODEL,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for root, dirs, files in os.walk(WORK_DIR):

        for file in files:

            full_path = os.path.join(
                root,
                file
            )

            relative_path = os.path.relpath(
                full_path,
                WORK_DIR
            )

            z.write(
                full_path,
                relative_path
            )


print(
    "Fixed decoder created:"
)

print(FIXED_MODEL)


# ---------------------------------------------------------
# Clean temporary folder
# ---------------------------------------------------------

shutil.rmtree(WORK_DIR)


# ---------------------------------------------------------
# Verify
# ---------------------------------------------------------

print("\nChecking file...")

print(
    "Exists:",
    os.path.exists(FIXED_MODEL)
)

print(
    "Size:",
    os.path.getsize(FIXED_MODEL),
    "bytes"
)


print("\nDONE!")