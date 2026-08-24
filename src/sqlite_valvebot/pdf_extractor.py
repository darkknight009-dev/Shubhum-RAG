from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from typing import Any

import pymupdf
from openai import OpenAI

XKIRO_BASE_URL = "https://api.xkiro.com/v1"
XKIRO_MODEL = "qwen/qwen3.8-max"


def _get_client() -> OpenAI:
    key = os.getenv("XKIRO_API_KEY")
    return OpenAI(api_key=key, base_url=XKIRO_BASE_URL, timeout=120.0)


def _render_page_image(page: pymupdf.Page, dpi: int = 200) -> bytes:
    mat = pymupdf.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    return pix.tobytes("png")


def _ocr_with_qwen(image_bytes: bytes) -> str | None:
    try:
        client = _get_client()
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        response = client.chat.completions.create(
            model=XKIRO_MODEL,
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Extract ALL text from this valve inspection form image. "
                                "Return the raw text exactly as it appears, preserving layout. "
                                "Include every field, value, checkbox, and handwritten text."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        )
        text = response.choices[0].message.content
        return text.strip() if text else None
    except Exception as exc:
        print(f"  [WARN] Qwen OCR failed: {exc}")
        return None


def _parse_ocr_text(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {
        "document_no": None,
        "document_revision": None,
        "protocol_no": None,
        "protocol_revision": None,
        "valve_serial_no": None,
        "size_mm": None,
        "model_type": None,
        "test_type": None,
        "cycles_completed_in_millions": None,
        "differential_pressure_mmhg": None,
        "magnification_used": None,
        "inspection_equipment_model": None,
        "inspection_equipment_serial": None,
        "inspector_name": None,
        "defects": [],
        "additional_observations_tissue": None,
        "additional_observations_frame_suture_cloth": None,
    }

    m = re.search(r"Document\s+(\d+)", text)
    if m:
        data["document_no"] = m.group(1)

    m = re.search(r"Rev\s+(\w+)", text)
    if m:
        data["document_revision"] = m.group(1)

    m = re.search(r"Protocol\s*Number[:\s]*([A-Z0-9\-]+)", text, re.IGNORECASE)
    if m:
        data["protocol_no"] = m.group(1)

    m = re.search(r"Valve\s*S/?N[:\s]*(\S+)", text, re.IGNORECASE)
    if m:
        raw = m.group(1).strip("/").strip()
        if raw and len(raw) > 2:
            data["valve_serial_no"] = raw

    m = re.search(r"Size\s*\(?mm\)?[:\s]*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        data["size_mm"] = float(m.group(1))

    for model_name in ["SAPIEN X4S", "SAPIEN X4", "SAPIEN 3 Ultra", "SAPIEN 3", "SAPIEN M3", "SAPIEN NEXUS"]:
        if model_name in text:
            data["model_type"] = model_name
            break

    if "Accelerated Wear Test" in text:
        data["test_type"] = "Accelerated Wear Test"
    elif "Hydrodynamic Test" in text:
        data["test_type"] = "Hydrodynamic Test"
    elif "Dynamic Failure Mode Test" in text:
        data["test_type"] = "Dynamic Failure Mode Test"

    m = re.search(r"Cycles\s+Completed\s*\(Millions\)[:\s]*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        data["cycles_completed_in_millions"] = float(m.group(1))

    m = re.search(r"Differential\s+Pressure\s*\(mmHg\)[:\s]*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        data["differential_pressure_mmhg"] = float(m.group(1))

    m = re.search(r"Magnification\s+Used.*?[:\s]*(\d+)\s*[xX]?", text, re.IGNORECASE)
    if m:
        data["magnification_used"] = m.group(1) + "X"

    m = re.search(r"Inspection\s+Equipment.*?Model[:\s]*(.+?)(?:Serial|IR#|\n)", text, re.IGNORECASE | re.DOTALL)
    if m:
        model = m.group(1).strip()
        if model and len(model) < 50:
            data["inspection_equipment_model"] = model

    m = re.search(r"Inspected\s+by[:\s]*(.+?)(?:Name|Signature|\n)", text, re.IGNORECASE | re.DOTALL)
    if m:
        name = m.group(1).strip()
        if name and len(name) < 50:
            data["inspector_name"] = name

    obs_tissue = re.search(
        r"Additional\s+Observations\s*\(Tissue\)[:\s]*(.+?)(?:Frame|SAPIEN|Inspection|F:|$)",
        text, re.IGNORECASE | re.DOTALL
    )
    if obs_tissue:
        obs = obs_tissue.group(1).strip()
        if obs and len(obs) > 2 and not obs.startswith("LEAFLET"):
            data["additional_observations_tissue"] = obs[:500]

    obs_frame = re.search(
        r"Additional\s+Observations\s*\(Frame.*?\)[:\s]*(.+?)(?:Inspection|SAPIEN|$)",
        text, re.IGNORECASE | re.DOTALL
    )
    if obs_frame:
        obs = obs_frame.group(1).strip()
        if obs and len(obs) > 2:
            data["additional_observations_frame_suture_cloth"] = obs[:500]

    return data


def extract_from_pdf(
    pdf_path: str | Path,
    *,
    use_ocr: bool = True,
) -> list[dict[str, Any]]:
    path = Path(pdf_path).expanduser().resolve()
    doc = pymupdf.open(str(path))

    records: list[dict[str, Any]] = []
    for page_num in range(len(doc)):
        page = doc[page_num]

        if use_ocr:
            image_bytes = _render_page_image(page, dpi=200)
            ocr_text = _ocr_with_qwen(image_bytes)
            if ocr_text:
                data = _parse_ocr_text(ocr_text)
                data["ocr_text"] = ocr_text
            else:
                raw_text = page.get_text()
                data = _parse_ocr_text(raw_text)
        else:
            raw_text = page.get_text()
            data = _parse_ocr_text(raw_text)

        has_valve_data = (
            data.get("valve_serial_no")
            or data.get("protocol_no")
            or data.get("model_type")
        )
        if has_valve_data:
            records.append({
                "source_file": f"{path.stem}__page_{page_num + 1}.pdf",
                "data": data,
            })
        else:
            print(f"  [SKIP] Page {page_num + 1}: no valve data found")

    doc.close()
    return records


def extract_all_pdfs(
    pdf_dir: str | Path,
    *,
    use_ocr: bool = True,
) -> dict[str, Any]:
    pdf_dir = Path(pdf_dir).expanduser().resolve()
    all_records: list[dict[str, Any]] = []
    errors: list[str] = []

    for pdf_file in sorted(pdf_dir.glob("*.pdf")):
        print(f"Processing: {pdf_file.name}")
        try:
            records = extract_from_pdf(pdf_file, use_ocr=use_ocr)
            all_records.extend(records)
            print(f"  Extracted {len(records)} records")
        except Exception as exc:
            errors.append(f"{pdf_file.name}: {exc}")
            print(f"  Error: {exc}")

    return {
        "records": all_records,
        "total_records": len(all_records),
        "errors": errors,
    }
