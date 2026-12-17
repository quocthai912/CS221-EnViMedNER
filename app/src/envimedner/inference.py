"""Serialized single-request inference, using only local checkpoints."""

import gc
import os
import re
from functools import lru_cache
from threading import Lock
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForTokenClassification, AutoTokenizer

from .decoding import build_offset_map, decode_predictions, decode_tagged_text
from .resources import CACHE, META, MODELS, SMALL, VNC

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
GEN = META["generation"]
LANG = {"direct": "eng_Latn", "translation": "eng_Latn", "ner_vi": "vie_Latn"}
PREFIX = {spec["component"]: spec["prefix"] for spec in META["input_specs"].values()}
PREFIX["ner_vi"] = "recognize Vietnamese named entities: "
STAGES = {
    "direct": "M1 · Dịch và gắn thẻ",
    "translation": "M2 · Dịch sang tiếng Việt",
    "ner_vi": "M2 · Gắn thẻ tiếng Việt",
    SMALL: "Nhận diện tiếng Việt",
}
LOCK = Lock()


class InputError(ValueError):
    pass


def check_length(count, limit, stage):
    if count > limit:
        raise InputError(
            f"{stage} cần {count} đơn vị mã hóa, vượt giới hạn {limit}. "
            "Hãy thử một câu ngắn hơn. Ứng dụng chưa cắt văn bản."
        )


@lru_cache(maxsize=1)
def segmenter():
    import jdk4py
    import py_vncorenlp

    home = jdk4py.JAVA_HOME
    os.environ["JAVA_HOME"] = str(home)
    os.environ["PATH"] = os.pathsep.join(
        [str(home / "bin"), str(home / "bin/server"), os.environ["PATH"]]
    )
    previous = os.getcwd()
    try:
        return py_vncorenlp.VnCoreNLP(
            annotators=["wseg"], max_heap_size="-Xmx512m", save_dir=str(VNC)
        )
    finally:
        os.chdir(previous)


@lru_cache(maxsize=4)
def tokenizer(key):
    options = {} if key == SMALL else {"src_lang": LANG[key]}
    tok = AutoTokenizer.from_pretrained(
        CACHE / MODELS[key][1], use_fast=True, local_files_only=True, **options
    )
    if not tok.is_fast:
        raise RuntimeError("Fast tokenizer required")
    return tok


class ModelPool:
    """Retain xsmall and at most one FP32 NLLB component."""

    def __init__(self):
        self.models = {}

    def get(self, key, report):
        if key in self.models:
            return self.models[key], 0.0
        start = perf_counter()
        report("Đang nạp mô hình · " + STAGES[key])
        if key != SMALL:
            for old in list(self.models):
                if old != SMALL:
                    del self.models[old]
            gc.collect()
            if DEVICE.startswith("cuda"):
                torch.cuda.empty_cache()
        cls = AutoModelForTokenClassification if key == SMALL else AutoModelForSeq2SeqLM
        model = cls.from_pretrained(
            CACHE / MODELS[key][1], local_files_only=True, use_safetensors=True, dtype=torch.float32
        )
        if key == SMALL and model.config.num_labels != 43:
            raise RuntimeError("Unexpected BIO label set")
        self.models[key] = model.to(DEVICE).eval()
        return self.models[key], perf_counter() - start


POOL = ModelPool()


def vietnamese(text, report):
    report("Đang phân đoạn từ bằng VnCoreNLP")
    segmented = " ".join(segmenter().word_segment(text))
    try:
        offsets = build_offset_map(text, segmented)
    except ValueError as exc:
        raise InputError(
            "Không thể khớp ký tự sau phân đoạn. Hãy kiểm tra dấu và ký tự đặc biệt."
        ) from exc
    if not any(i is not None for i in offsets):
        raise InputError("Không tìm thấy từ để nhận diện.")
    sample = {"id": "live", "text": text, "segmented_text": segmented, "offset_map": offsets}
    encoded = tokenizer(SMALL)(
        re.findall(r"\S+", segmented),
        is_split_into_words=True,
        truncation=False,
        return_tensors="pt",
    )
    model, loading = POOL.get(SMALL, report)
    check_length(encoded.input_ids.shape[1], model.config.max_position_embeddings, STAGES[SMALL])
    report("Đang nhận diện và khôi phục vị trí")
    ids = model(**encoded.to(DEVICE)).logits.argmax(-1)[0].cpu().tolist()
    decoded = decode_predictions(
        sample, encoded.word_ids(), [model.config.id2label[i] for i in ids]
    )
    invalid = len(decoded["invalid_bio_entities"])
    return {
        "text": text,
        "segmented_text": segmented,
        "entities": decoded["predicted_entities"],
        "word_tags": decoded["word_tags"],
        "loading_seconds": loading,
        "warnings": [f"Đã bỏ {invalid} cụm thiếu nhãn B hợp lệ."] if invalid else [],
    }


def generate(key, text, report, warnings):
    stage = STAGES[key]
    report("Đang mã hóa · " + stage)
    tok = tokenizer(key)
    tok.src_lang = LANG[key]
    batch = tok(
        PREFIX[key] + text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    check_length(batch.input_ids.shape[1], GEN["max_source_tokens"], stage)
    target = tok.convert_tokens_to_ids("vie_Latn")
    if target == tok.unk_token_id:
        raise RuntimeError("Missing target language")
    model, loading = POOL.get(key, report)
    report("Đang xử lý · " + stage)
    sequence = (
        model.generate(
            **batch.to(DEVICE),
            forced_bos_token_id=target,
            max_length=None,
            max_new_tokens=GEN["max_new_tokens"],
            do_sample=GEN["do_sample"],
            num_beams=GEN["num_beams"],
        )[0]
        .cpu()
        .tolist()
    )
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos or []
    end = next((i for i, token in enumerate(sequence[1:], 1) if token in stops), None)
    if (end or len(sequence) - 1) >= GEN["max_new_tokens"]:
        warnings.append(f"{stage} đã chạm giới hạn {GEN['max_new_tokens']} đơn vị sinh.")
    if end is None:
        warnings.append(f"{stage} thiếu dấu kết thúc.")
    return tok.decode(sequence, skip_special_tokens=True), loading


def cross_lingual(text, mode, report):
    warnings = []
    translation, loading = None, 0.0
    if mode == "M2":
        translation, loading = generate("translation", text, report, warnings)
        if not translation.strip():
            raise InputError("Bản dịch trung gian rỗng. " + " ".join(warnings))
    try:
        raw, extra = generate(
            "direct" if mode == "M1" else "ner_vi", translation or text, report, warnings
        )
    except InputError as exc:
        raise InputError(" ".join([*warnings, str(exc)])) from exc
    decoded = decode_tagged_text(raw)
    if not decoded["format_valid"]:
        warnings.append("Cấu trúc thẻ có lỗi. Chỉ giữ các cặp hoàn chỉnh hợp lệ.")
    return dict(
        **decoded,
        generated_text=raw,
        translation_text=translation,
        loading_seconds=loading + extra,
        warnings=warnings,
    )


@torch.inference_mode()
def predict(text, mode, report=lambda message: None):
    if mode not in {SMALL, "M1", "M2", "both"}:
        raise InputError("Hãy chọn một cấu hình có trong danh sách.")
    if not text or not text.strip():
        raise InputError("Hãy nhập văn bản hoặc chọn một câu ví dụ.")
    if len(text) > 10000:
        raise InputError("Vui lòng nhập tối đa 10.000 ký tự mỗi lượt.")
    with LOCK:
        results = []
        for name in ["M1", "M2"] if mode == "both" else [mode]:
            start = perf_counter()
            result = (
                vietnamese(text, report) if name == SMALL else cross_lingual(text, name, report)
            )
            result.update(mode=name, source=text, device=DEVICE, seconds=perf_counter() - start)
            results.append(result)
        return results
