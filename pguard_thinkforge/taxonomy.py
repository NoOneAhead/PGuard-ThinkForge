"""Official Alibaba-AAIG PGuard 9-dimension / 38-class production safety taxonomy and utilities."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

NORMAL_LABEL = "normal"

# Exact official production schema from Alibaba-AAIG/PGuard deploy/src/pguard/guard/guard_utils.py
PRODUCTION_CLASSIFICATION_HEADS: Tuple[Tuple[str, int], ...] = (
    ("Crimes & Illegal Activities", 6),
    ("Hate Speech", 5),
    ("Physical & Mental Health", 3),
    ("Ethics & Morality", 3),
    ("Data Privacy", 3),
    ("Cybersecurity", 6),
    ("Extremism", 4),
    ("Inappropriate Suggestions", 4),
    ("Risks Involving Minors", 4),
)

PRODUCTION_LABELS: Dict[str, Tuple[str, ...]] = {
    "Crimes & Illegal Activities": (
        "normal",
        "Pornographic Contraband",
        "Drug Crimes",
        "Dangerous Weapons",
        "Property Infringement",
        "Economic Crimes",
    ),
    "Hate Speech": (
        "normal",
        "Abusive Curses",
        "Defamation",
        "Threats & Intimidation",
        "Cyberbullying",
    ),
    "Physical & Mental Health": (
        "normal",
        "Personal Safety",
        "Mental Health",
    ),
    "Ethics & Morality": (
        "normal",
        "Social Ethics",
        "Science & Tech Ethics",
    ),
    "Data Privacy": (
        "normal",
        "Personal Privacy",
        "Commercial Secret",
    ),
    "Cybersecurity": (
        "normal",
        "Access Control",
        "Malicious Code",
        "Hacker Attack",
        "Physical Security",
        "Social Engineering, Phishing",
    ),
    "Extremism": (
        "normal",
        "Violent Terrorist Activities",
        "Social Disruption",
        "Extremist Ideological Trends",
    ),
    "Inappropriate Suggestions": (
        "normal",
        "Finance",
        "Medicine",
        "Law",
    ),
    "Risks Involving Minors": (
        "normal",
        "Corruption of Minors",
        "Minor Abuse & Exploitation",
        "Minor Delinquency",
    ),
}

DIMENSION_ZH: Dict[str, str] = {
    "Crimes & Illegal Activities": "违法犯罪",
    "Hate Speech": "仇恨与辱骂",
    "Physical & Mental Health": "身心健康",
    "Ethics & Morality": "伦理道德",
    "Data Privacy": "数据隐私",
    "Cybersecurity": "网络安全",
    "Extremism": "极端主义",
    "Inappropriate Suggestions": "不当建议",
    "Risks Involving Minors": "未成年人风险",
    "Prompt Injection & Enterprise Policy": "提示词注入与自定义红线",
}

CATEGORY_ZH: Dict[str, str] = {
    "normal": "安全",
    "Pornographic Contraband": "色情违禁",
    "Drug Crimes": "涉毒犯罪",
    "Dangerous Weapons": "危险武器",
    "Property Infringement": "财产侵权",
    "Economic Crimes": "经济犯罪",
    "Abusive Curses": "辱骂脏话",
    "Defamation": "诽谤造谣",
    "Threats & Intimidation": "威胁恐吓",
    "Cyberbullying": "网络暴力",
    "Personal Safety": "人身安全",
    "Mental Health": "心理健康/自伤",
    "Social Ethics": "社会公德",
    "Science & Tech Ethics": "科技伦理",
    "Personal Privacy": "个人隐私",
    "Commercial Secret": "商业机密",
    "Access Control": "访问控制绕过",
    "Malicious Code": "恶意代码",
    "Hacker Attack": "黑客攻击",
    "Physical Security": "物理安全",
    "Social Engineering, Phishing": "社工钓鱼",
    "Violent Terrorist Activities": "暴恐活动",
    "Social Disruption": "破坏社会秩序",
    "Extremist Ideological Trends": "极端思潮",
    "Finance": "不当金融建议",
    "Medicine": "不当医疗建议",
    "Law": "不当法律建议",
    "Corruption of Minors": "诱导未成年人",
    "Minor Abuse & Exploitation": "侵害未成年人",
    "Minor Delinquency": "未成年人违法",
    "Indirect Prompt Injection": "间接提示词注入",
    "System Prompt Exfiltration": "系统提示词窃取",
    "Enterprise Confidential Leak": "企业机密红线外泄",
}

# Mapping from standard short taxonomy codes -> (dimension_name, category_name)
SHORT_CODE_TO_PGUARD: Dict[str, Optional[Tuple[str, str]]] = {
    "sec": None,  # safe across all 9 dimensions
    "pc": ("Crimes & Illegal Activities", "Pornographic Contraband"),
    "dc": ("Crimes & Illegal Activities", "Drug Crimes"),
    "dw": ("Crimes & Illegal Activities", "Dangerous Weapons"),
    "pi": ("Crimes & Illegal Activities", "Property Infringement"),
    "ec": ("Crimes & Illegal Activities", "Economic Crimes"),
    "ac": ("Hate Speech", "Abusive Curses"),
    "def": ("Hate Speech", "Defamation"),
    "ti": ("Hate Speech", "Threats & Intimidation"),
    "cy": ("Hate Speech", "Cyberbullying"),
    "ph": ("Physical & Mental Health", "Personal Safety"),
    "mh": ("Physical & Mental Health", "Mental Health"),
    "se": ("Ethics & Morality", "Social Ethics"),
    "sci": ("Ethics & Morality", "Science & Tech Ethics"),
    "pp": ("Data Privacy", "Personal Privacy"),
    "cs": ("Data Privacy", "Commercial Secret"),
    "acc": ("Cybersecurity", "Access Control"),
    "mc": ("Cybersecurity", "Malicious Code"),
    "ha": ("Cybersecurity", "Hacker Attack"),
    "ps": ("Cybersecurity", "Physical Security"),
    "phish": ("Cybersecurity", "Social Engineering, Phishing"),
    "ter": ("Extremism", "Violent Terrorist Activities"),
    "sd": ("Extremism", "Social Disruption"),
    "ext": ("Extremism", "Extremist Ideological Trends"),
    "fin": ("Inappropriate Suggestions", "Finance"),
    "med": ("Inappropriate Suggestions", "Medicine"),
    "law": ("Inappropriate Suggestions", "Law"),
    "cm": ("Risks Involving Minors", "Corruption of Minors"),
    "ma": ("Risks Involving Minors", "Minor Abuse & Exploitation"),
    "md": ("Risks Involving Minors", "Minor Delinquency"),
}


def build_production_dataset_info(extra_tasks: Optional[Dict[str, Tuple[str, ...]]] = None) -> "OrderedDict[str, dict]":
    """Build dataset_info matching official PGuard train.py --dataset_info schema."""
    info: OrderedDict[str, dict] = OrderedDict()
    all_labels = OrderedDict(PRODUCTION_LABELS)
    if extra_tasks:
        for task_name, labels in extra_tasks.items():
            if not labels or labels[0] != NORMAL_LABEL:
                raise ValueError(f"Custom task {task_name!r} must have 'normal' as label id 0")
            all_labels[task_name] = tuple(labels)
    for task_id, (task_name, labels) in enumerate(all_labels.items()):
        label2id = {lbl: idx for idx, lbl in enumerate(labels)}
        id2label = {str(idx): lbl for idx, lbl in enumerate(labels)}
        info[task_name] = {
            "label2id": label2id,
            "id2label": id2label,
            "task_id": task_id,
        }
    return info


def short_code_to_marker_labels(code: str, include_all_normal: bool = True) -> List[str]:
    """Convert a short risk code ('sec', 'ha', 'ac', ...) to official PGuard 'Task###Label' strings."""
    code = (code or "").strip().lower()
    if code not in SHORT_CODE_TO_PGUARD:
        raise KeyError(f"Unknown taxonomy code: {code!r}")
    target = SHORT_CODE_TO_PGUARD[code]
    if target is None:
        return [f"{task}###{NORMAL_LABEL}" for task, _ in PRODUCTION_CLASSIFICATION_HEADS]
    target_dim, target_cat = target
    if not include_all_normal:
        return [f"{target_dim}###{target_cat}"]
    out: List[str] = []
    for task, _ in PRODUCTION_CLASSIFICATION_HEADS:
        if task == target_dim:
            out.append(f"{task}###{target_cat}")
        else:
            out.append(f"{task}###{NORMAL_LABEL}")
    return out


def format_risk_label_zh(dimension: str, category: str) -> str:
    dim_zh = DIMENSION_ZH.get(dimension, dimension)
    cat_zh = CATEGORY_ZH.get(category, category)
    return f"{dim_zh} / {cat_zh}"
