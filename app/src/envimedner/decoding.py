"""Offset alignment and final decoders extracted from notebooks 02 and 03."""

import re
import unicodedata
from html.parser import HTMLParser

from seqeval.metrics.sequence_labeling import get_entities

# Supported Vietnamese tone relocations
TONE_MARKS = (
    "\u0300",  # Grave
    "\u0301",  # Acute
    "\u0303",  # Tilde
    "\u0309",  # Hook above
    "\u0323",  # Dot below
)

TONE_SHIFTS = set()

for first, second in ("oa", "oe", "uy"):
    for tone in TONE_MARKS:
        before = unicodedata.normalize("NFC", first + tone) + second

        after = first + unicodedata.normalize("NFC", second + tone)

        TONE_SHIFTS.add((before, after))
        TONE_SHIFTS.add((after, before))


def indexed_characters(text):
    return [(index, char) for index, char in enumerate(text) if not char.isspace() and char != "_"]


def build_offset_map(original, segmented):
    original_chars = indexed_characters(original)
    segmented_chars = indexed_characters(segmented)

    if len(original_chars) != len(segmented_chars):
        raise ValueError("Character count mismatch")

    offset_map = [None] * len(segmented)
    i = 0

    while i < len(original_chars):
        orig_idx, orig_char = original_chars[i]
        seg_idx, seg_char = segmented_chars[i]

        # Exact character match
        if orig_char == seg_char:
            offset_map[seg_idx] = orig_idx
            i += 1
            continue

        # Vietnamese tone relocation
        if i + 1 < len(original_chars):
            next_orig_idx, next_orig_char = original_chars[i + 1]
            next_seg_idx, next_seg_char = segmented_chars[i + 1]

            before = orig_char + next_orig_char
            after = seg_char + next_seg_char

            same_case = all(a.isupper() == b.isupper() for a, b in zip(before, after))

            if (
                (before.lower(), after.lower()) in TONE_SHIFTS
                and next_orig_idx == orig_idx + 1
                and next_seg_idx == seg_idx + 1
                and same_case
            ):
                offset_map[seg_idx] = orig_idx
                offset_map[next_seg_idx] = next_orig_idx

                i += 2
                continue

        raise ValueError(
            f"Character mismatch: "
            f"{orig_char!r} -> {seg_char!r} "
            f"at original={orig_idx}, segmented={seg_idx}"
        )

    return offset_map


def decode_predictions(sample, word_ids, predicted_labels):
    matches = list(re.finditer(r"\S+", sample["segmented_text"]))

    assert len(word_ids) == len(predicted_labels)

    # 1. First subword decoding
    first_indices = {}

    for i, word_id in enumerate(word_ids):
        if word_id is not None:
            first_indices.setdefault(word_id, i)

    assert set(first_indices) == set(range(len(matches)))

    word_tags = [predicted_labels[first_indices[i]] for i in range(len(matches))]

    entities = []
    invalid_entities = []

    # 2. Entity extraction
    for label, first, last in get_entities(word_tags):
        # 3. Restore original character offsets
        seg_start = matches[first].start()
        seg_end = matches[last].end()

        original_indices = [i for i in sample["offset_map"][seg_start:seg_end] if i is not None]

        assert original_indices

        start = min(original_indices)
        end = max(original_indices) + 1

        entity = {"start": start, "end": end, "text": sample["text"][start:end], "label": label}

        # 4. Enforce strict IOB2
        if word_tags[first] != f"B-{label}":
            invalid_entities.append(entity)
            continue

        entities.append(entity)

    return {
        "id": sample["id"],
        "word_tags": word_tags,
        "predicted_entities": entities,
        "invalid_bio_entities": invalid_entities,
    }


# Official MedMentions ST21pv semantic types
# https://github.com/chanzuckerberg/MedMentions/blob/master/st21pv/ReadMe.md
TAG_TO_CODE = {
    "VIRUS": "T005",
    "BACTERIUM": "T007",
    "ANATOMICAL_STRUCTURE": "T017",
    "BODY_SYSTEM": "T022",
    "BODY_SUBSTANCE": "T031",
    "FINDING": "T033",
    "INJURY_OR_POISONING": "T037",
    "BIOLOGIC_FUNCTION": "T038",
    "HEALTH_CARE_ACTIVITY": "T058",
    "RESEARCH_ACTIVITY": "T062",
    "MEDICAL_DEVICE": "T074",
    "SPATIAL_CONCEPT": "T082",
    "BIOMEDICAL_OCCUPATION_OR_DISCIPLINE": "T091",
    "ORGANIZATION": "T092",
    "PROFESSIONAL_OR_OCCUPATIONAL_GROUP": "T097",
    "POPULATION_GROUP": "T098",
    "CHEMICAL": "T103",
    "FOOD": "T168",
    "INTELLECTUAL_PRODUCT": "T170",
    "CLINICAL_ATTRIBUTE": "T201",
    "EUKARYOTE": "T204",
}

VALID_TAGS = set(TAG_TO_CODE.values())
# Accept either semantic type names or the corresponding T-codes
LABEL_TO_CODE = {**TAG_TO_CODE, **{code: code for code in VALID_TAGS}}

# Recognize shortened semantic type names observed in model outputs
LABEL_ALIASES = {"BIOMEDICAL_DISCIPLINE": "T091", "PROFESSIONAL_GROUP": "T097"}

LABEL_TO_CODE.update(LABEL_ALIASES)


class RecoveringEntityParser(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=False)

        self.source = source
        self.line_starts = [0] + [match.end() for match in re.finditer("\n", source)]
        self.parts = []
        self.position = 0
        self.stack = []
        self.candidates = []
        self.errors = []

    def append_text(self, text):
        self.parts.append(text)
        self.position += len(text)

    def record_error(self, message):
        self.errors.append(message)

        # Incomplete or malformed content invalidates open spans
        for frame in self.stack:
            frame["tainted"] = True

    def source_here(self):
        line, column = self.getpos()
        offset = self.line_starts[line - 1] + column
        return self.source[offset:]

    def handle_data(self, data):
        if re.search(r"</?[A-Za-z_]", data):
            self.record_error("Malformed markup in text")

        self.append_text(data)

    def handle_entityref(self, name):
        match = re.match(r"&" + re.escape(name) + r";?", self.source_here())
        self.append_text(match.group(0))

    def handle_charref(self, name):
        match = re.match(r"&#" + re.escape(name) + r";?", self.source_here())
        self.append_text(match.group(0))

    def handle_starttag(self, tag, attrs):
        raw = self.get_starttag_text()
        match = re.fullmatch(r"<([A-Za-z][A-Za-z0-9_]*)\s*>", raw)

        if not match:
            self.record_error("Malformed or unsupported opening tag")
            self.append_text(raw)
            return

        name = match.group(1)
        label = LABEL_TO_CODE.get(name)

        if label is None:
            self.record_error(f"Unknown label: {name}")

        self.stack.append(
            {
                "name": name,
                "label": label,
                "start": self.position,
                "depth": len(self.stack),
                "tainted": label is None,
            }
        )

    def handle_endtag(self, tag):
        match = re.match(r"</([A-Za-z][A-Za-z0-9_]*)\s*>", self.source_here())

        if not match:
            self.record_error("Malformed closing tag")
            return

        name = match.group(1)

        if not self.stack or self.stack[-1]["name"] != name:
            self.record_error(f"Mismatched or unmatched closing tag: {name}")

            # Discard crossed spans without inventing closing tags
            for index in range(len(self.stack) - 1, -1, -1):
                if self.stack[index]["name"] == name:
                    del self.stack[index:]
                    break

            return

        frame = self.stack.pop()

        if frame["tainted"]:
            return

        entity_text = "".join(self.parts)[frame["start"] : self.position]

        if not entity_text.strip():
            self.record_error(f"Empty entity: {name}")
            return

        self.candidates.append(
            {
                "start": frame["start"],
                "end": self.position,
                "text": entity_text,
                "label": frame["label"],
                "depth": frame["depth"],
            }
        )

    def handle_startendtag(self, tag, attrs):
        self.record_error(f"Unsupported self-closing tag: {tag}")

    def handle_comment(self, data):
        self.record_error("Unsupported comment")
        self.append_text(f"<!--{data}-->")

    def handle_decl(self, decl):
        self.record_error("Unsupported declaration")
        self.append_text(f"<!{decl}>")

    def finish(self):
        self.feed(self.source)

        # Preserve incomplete trailing markup that HTMLParser may discard
        pending = self.rawdata
        self.close()

        if re.match(r"</?[A-Za-z_]", pending):
            self.record_error("Incomplete trailing markup")
            self.append_text(pending)

        text = "".join(self.parts)

        if self.stack:
            self.record_error("Unclosed tags: " + ", ".join(frame["name"] for frame in self.stack))

        if re.search(r"</?[A-Za-z_]", text):
            self.record_error("Malformed markup remains in text")

        # Keep outermost complete spans, preserving repeated mentions
        entities = []

        for entity in sorted(
            self.candidates, key=lambda item: (item["start"], -item["end"], item["depth"])
        ):
            if re.search(r"</?[A-Za-z_]", entity["text"]):
                self.record_error("Malformed markup inside entity")
                continue

            if entities and entity["end"] <= entities[-1]["end"]:
                continue

            assert not entities or entity["start"] >= entities[-1]["end"]

            assert text[entity["start"] : entity["end"]] == entity["text"]

            entities.append({key: value for key, value in entity.items() if key != "depth"})

        errors = list(dict.fromkeys(self.errors))
        format_valid = not errors

        if not entities:
            errors.append("No recoverable entities")

        return {
            "text": text,
            "entities": entities,
            "format_valid": format_valid,
            "is_valid": format_valid and bool(entities),
            "has_entities": bool(entities),
            "errors": errors,
            "decoding_policy": "recover_complete_pairs_keep_outermost",
        }


def decode_tagged_text(tagged_text):
    return RecoveringEntityParser(tagged_text).finish()
