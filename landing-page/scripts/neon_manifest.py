"""Pure helpers for building the Neon batch-editor manifest.

Kept dependency-free on purpose (no fastapi/auth_api import), mirroring
paco_api.py's/staffline_adapter.py's split of DB/framework-independent
logic out of the routers that use it -- mei_api.py pulls in auth_api (and
so fastapi, psycopg2, jose, bcrypt, slowapi, plus a hard MOTHRA_SECRET
requirement at import time), which the CI "DB-independent scripts tests"
step (.github/workflows/tests.yml) does not install, so a helper meant to
be unit tested from tests/ can't live directly in mei_api.py.
"""
from datetime import datetime, timezone


def neon_manifest_title(mei_name: str) -> str:
    """Strip mei_files.name's own ".mei" suffix before handing it to Neon
    as the manifest title.

    mei_files.name is stored as "{stem}.mei" (useEncodingFlow.ts) because
    MeiTab.tsx's export button uses it directly as a whole filename. Neon's
    own "Get MEI" download handler (neon/src/utils/EditControls.ts) always
    appends ".mei" to the manifest's title on top of whatever's there
    (matching encode_to_mei.build_neon_manifest's bare "title": stem for the
    CLI/standalone path) -- so handing Neon a title that already ends in
    ".mei" doubles it into "{stem}.mei.mei" on download (mothra#318).
    """
    return mei_name[:-4] if mei_name.lower().endswith(".mei") else mei_name


def build_edit_manifest(*, manifest_id: str, annotation_id: str, mei_name: str,
                        image_ref: str, content_url: str) -> dict:
    """The manifest for one page's Neon edit session.

    Every key here is required by Neon's NeonSchema.json. ``timestamp`` was
    missing until 2026-12-22, so Neon logged "Unable to parse the manifest"
    for every page (and carried on).
    """
    return {
        "@context": [
            "http://www.w3.org/ns/anno.jsonld",
            {
                "schema": "http://schema.org/",
                "title": "schema:name",
                "timestamp": "schema:dateModified",
                "image": {"@id": "schema:image", "@type": "@id"},
                "mei_annotations": {"@id": "Annotation", "@type": "@id", "@container": "@list"},
            },
        ],
        "@id": f"urn:uuid:{manifest_id}",
        "title": neon_manifest_title(mei_name),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image": image_ref,
        "mei_annotations": [{
            "id": f"urn:uuid:{annotation_id}",
            "type": "Annotation",
            "body": content_url,
            "target": image_ref,
        }],
    }
