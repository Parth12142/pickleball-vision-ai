"""Paired final-call and optional blind event measurements for benchmark_rallies."""

from collections import Counter, defaultdict
from statistics import mean


def validate_annotation(label):
    """Optional labels live inside the locked rally. Missing measurements stay unknown."""
    check = label.get("bounce_check", {})
    if not isinstance(check, dict):
        raise ValueError("bounce_check must be an object")
    tags = check.get("conditions", [])
    if not isinstance(tags, list) or any(not isinstance(t, str) or not t.strip() for t in tags):
        raise ValueError("bounce_check.conditions must contain nonempty strings")
    for field in ("paddle_contact", "occluded"):
        if check.get(field) is not None and type(check[field]) is not bool:
            raise ValueError(f"Invalid bounce_check.{field}")
    previous = label["start_frame"] - 1
    for key in ("first_frame", "second_frame"):
        if check.get(key) is None:
            continue
        span = check[key]
        if type(span) is int:
            span = [span, span]
        if (not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span)
                or not previous < span[0] <= span[1] <= label["end_frame"]):
            raise ValueError(f"Invalid or overlapping bounce_check.{key}")
        previous = span[1]


def _ratio(a, b):
    return round(a / b, 6) if b else None


def _metrics(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, labeled=counts["labeled"], positives=tp+fn,
                precision=_ratio(tp, tp+fp), recall=_ratio(tp, tp+fn), f1=_ratio(2*tp, 2*tp+fp+fn),
                automatic_coverage=_ratio(counts["resolved"], counts["labeled"]),
                automatic_precision=_ratio(counts["correct"], counts["automatic"]))


class BounceMetrics:
    """One-to-one boundary matches, including extra calls and unresolved positives."""

    def __init__(self):
        self.total = Counter()
        self.groups = defaultdict(Counter)
        self.by_rule = defaultdict(Counter)
        self.errors = []
        self.changed = []
        self.audit = Counter()
        self.timing = {"first": [], "second": []}

    def add(self, name, details, times, tags):
        for detail in details:
            label, pred = detail["expected"] or {}, detail["predicted"] or {}
            check = label.get("bounce_check", {})
            diag = pred.get("double_bounce_review") or {}
            automatic = pred.get("winner_team") in ("A", "B")
            positive = label.get("reason") == "DOUBLE_BOUNCE"
            called = automatic and pred.get("fault_type") == "DOUBLE_BOUNCE"
            correct = detail["status"] == "CORRECT"
            counts = Counter(labeled=int(bool(label)), automatic=int(automatic),
                             resolved=int(bool(label) and automatic), correct=int(correct),
                             tp=int(positive and correct), fp=int(called and not correct),
                             fn=int(positive and not correct))
            self.total.update(counts)
            if label:
                self.by_rule[label["reason"]].update(counts)
            for tag in set(tags).union(check.get("conditions", ())):
                self.groups[tag].update(counts)
            event = dict(clip=name, start_frame=label.get("start_frame"), frame=pred.get("frame_idx"),
                         expected=label.get("reason"), expected_team=label.get("winner_team"),
                         call=pred.get("fault_type"), team=pred.get("winner_team"),
                         blockers=diag.get("promotion_blockers", []))
            if counts["fp"] or counts["fn"]:
                self.errors.append(dict(event, fp=bool(counts["fp"]), fn=bool(counts["fn"])))
            if pred.get("recovered_double_bounce"):
                self.changed.append(event)
            if positive:
                for key, field in (("first", "first_landing_frame"), ("second", "second_bounce_frame")):
                    span = check.get(key + "_frame")
                    if span is None:
                        continue
                    self.audit[key + "_annotated"] += 1
                    if type(span) is int:
                        span = [span, span]
                    f = pred.get(field, pred.get("frame_idx") if key == "second" else None)
                    if called and f in times:
                        nearest = min(span[1], max(f, span[0]))
                        self.timing[key].append(abs(times[f] - times[nearest]))
            if not diag:
                continue
            self.audit["candidate_pairs"] += 1
            alignment = diag.get("alignment", {})
            self.audit["alignment_failures"] += int(alignment.get("status") != "aligned" or
                (alignment.get("drift", False) and not alignment.get("local_override_verified")))
            if check.get("occluded") is True:
                self.audit["occluded_pairs"] += 1
                self.audit["classified_gaps"] += int(bool(diag.get("occlusion_intervals")))
            risk = diag.get("paddle")
            if check.get("paddle_contact") is None or not risk:
                continue
            contact = check["paddle_contact"]
            self.audit["paddle_labeled"] += 1
            flagged = risk == "possible paddle contact" or "recorded paddle contact" in diag.get("blockers", ())
            if risk == "unresolved player reach" and not flagged:
                self.audit["paddle_unresolved"] += 1
            elif flagged and not contact:
                self.audit["false_paddle_flags"] += 1
            elif not flagged and contact:
                self.audit["missed_paddle_contacts"] += 1

    def report(self):
        c = self.total
        a = self.audit
        return {
            **_metrics(c),
            "targets": {
                "precision_at_least_97pct": bool(c["tp"] and 100*c["tp"] >= 97*(c["tp"]+c["fp"])),
                "recall_at_least_90pct": bool(c["tp"] and 100*c["tp"] >= 90*(c["tp"]+c["fn"])),
            },
            "timing": {k: dict(annotated=a[k+"_annotated"], measured=len(v),
                               mae_ms=round(mean(v)*1000, 2) if v else None) for k, v in self.timing.items()},
            "diagnostics": {
                "candidate_pairs": a["candidate_pairs"],
                "alignment_failure_rate": _ratio(a["alignment_failures"], a["candidate_pairs"]),
                "occluded_pairs": a["occluded_pairs"],
                "gap_classification_rate": _ratio(a["classified_gaps"], a["occluded_pairs"]),
                "paddle_labeled": a["paddle_labeled"],
                **{k: a[k] if a["paddle_labeled"] else None for k in
                   ("false_paddle_flags", "missed_paddle_contacts", "paddle_unresolved")},
            },
            "by_expected_rule": {
                k: dict(labeled=v["labeled"], resolved=v["resolved"], correct=v["correct"],
                        wrong=v["resolved"]-v["correct"])
                for k, v in sorted(self.by_rule.items())
            },
            "by_condition": {key: _metrics(v) for key, v in sorted(self.groups.items())},
            "fp_or_fn": self.errors, "recovered": self.changed,
        }
