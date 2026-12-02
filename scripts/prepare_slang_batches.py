#!/usr/bin/env python3
"""Select high-value Pokémon entities for Chinese nickname/battle-slang LLM enrichment
and split them into compact ~110-item JSON batches (zero output truncation risk)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BATCH_DIR = DATA_DIR / "annotation_batches"
BATCH_DIR.mkdir(parents=True, exist_ok=True)


def chunk_list(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> None:
    docs: list[dict[str, Any]] = json.loads((DATA_DIR / "pokemon_base_raw.json").read_text(encoding="utf-8"))

    # 1. Select ~550 high-interest Pokémon (all Gen 1 iconic/final/legendary, all BST >= 470, all legendaries/mythicals,
    #    plus iconic pre-evolutions with dex_num <= 151 or famous starters/memes)
    iconic_low_bst_zh = {
        "皮卡丘", "伊布", "鲤鱼王", "可达鸭", "胖丁", "喵喵", "百变怪", "呆呆兽", "波克比", "皮丘",
        "利欧路", "迷你龙", "幼基拉斯", "圆陆鲨", "索罗亚", "谜拟丘", "勾魂眼", "大嘴娃", "图图犬",
        "脱壳忍者", "果然翁", "黑暗鸦", "长毛猪", "多边兽2", "多边兽Ⅱ", "吉利蛋", "彷徨夜灵", "煤炭龟",
        "大嘴鸥", "败露球菇", "好坏星", "爱管侍", "一家鼠", "盐石宝", "米立龙", "随风球", "巴大蝶",
        "大针蜂", "妙蛙种子", "小火龙", "杰尼龟", "木守宫", "火稚鸡", "水跃鱼", "波加曼", "润水鸭",
        "呆火鳄", "新叶喵", "甲贺忍蛙", "路卡利欧", "沙奈朵", "木木枭", "火斑喵", "球球海狮",
    }
    pkm_selected: list[dict[str, Any]] = []
    for d in docs:
        if d["entity_type"] != "Pokemon":
            continue
        bst = int(d.get("bst") or 0)
        is_special = ("传说宝可梦" in d["base_text"]) or ("幻之宝可梦" in d["base_text"])
        if bst >= 475 or is_special or d["zh_name"] in iconic_low_bst_zh:
            pkm_selected.append(
                {
                    "id": d["id"],
                    "type": "Pokemon",
                    "dex": d["dex_num"],
                    "zh_name": d["zh_name"],
                    "en": d["title"],
                    "types": d.get("types_zh", []),
                    "bst": bst,
                    "abilities": d.get("abilities_zh", []),
                }
            )

    # 2. All 310 main-series Abilities
    ab_selected = [
        {
            "id": d["id"],
            "type": "Ability",
            "zh_name": d["zh_name"],
            "en": d["title"],
            "hint": next((ln for ln in d["base_text"].splitlines() if "官方中文说明" in ln or "对战机制详解" in ln), "")[:140],
        }
        for d in docs
        if d["entity_type"] == "Ability"
    ]

    # 3. Core Competitive Battle Items (skip repetitive Z-crystals/memories/drives unless iconic; keep held items, berries, mega stones)
    item_selected: list[dict[str, Any]] = []
    for d in docs:
        if d["entity_type"] != "Item":
            continue
        en_low = d["title"].lower()
        if any(skip in en_low for skip in ("ium z", "memory", "fossil", "mail", "sweet", "nectar")):
            continue
        if en_low.endswith("ite") and "eviolite" not in en_low and "metronome" not in en_low:
            # Mega stones are self-explanatory ("喷火龙进化石X"); skip LLM slang annotation (handled deterministically)
            continue
        item_selected.append(
            {
                "id": d["id"],
                "type": "Item",
                "zh_name": d["zh_name"],
                "en": d["title"],
                "hint": next((ln for ln in d["base_text"].splitlines() if "官方中文说明" in ln or "对战效果详解" in ln), "")[:140],
            }
        )

    # 4. High-impact Competitive Moves (priority != 0, status utility moves, power >= 80, or signature iconic moves)
    move_selected: list[dict[str, Any]] = []
    for d in docs:
        if d["entity_type"] != "Move":
            continue
        prio = int(d.get("priority") or 0)
        pw_raw = str(d.get("power") or "")
        pw = int(pw_raw) if pw_raw.isdigit() else 0
        is_status = "变化" in str(d.get("damage_class") or "")
        desc_line = next((ln for ln in d["base_text"].splitlines() if "对战机制详解" in ln or "官方中文说明" in ln), "")
        key_kw = any(
            k in desc_line.lower()
            for k in (
                "switch", "weather", "terrain", "hazard", "stealth rock", "spikes", "burn", "paralyze",
                "sleep", "protect", "trick room", "tailwind", "priority", "boost", "substitute", "knock off",
                "recover", "heal", "pivots", "flinch", "hazard",
            )
        )
        if prio != 0 or pw >= 85 or (is_status and key_kw) or d["zh_name"] in {
            "拍落", "急速折返", "伏特替换", "快速折返", "隐形岩", "撒菱", "毒菱", "黏黏网",
            "戏法空间", "顺风", "守住", "看穿", "王者盾牌", "击掌奇袭", "鬼火", "电磁波",
            "剧毒", "蘑菇孢子", "哈欠", "挑衅", "再再来一次", "再来一次", "清除浓雾", "高速旋转",
            "自我再生", "羽栖", "晨光", "光合作用", "替身", "剑舞", "诡计", "龙之舞", "蝶舞",
            "冥想", "健美", "破壳", "腹鼓", "接棒", "同命", "灭亡之歌", "临别礼物", "戏法",
            "掉包", "冰冻之风", "大声咆哮", "抛下狠话", "广域防守", "快速防守", "帮助", "看我嘛",
            "愤怒粉", "交换场地", "清除之烟", "黑雾", "吹飞", "吼叫", "定身法",
        }:
            move_selected.append(
                {
                    "id": d["id"],
                    "type": "Move",
                    "zh_name": d["zh_name"],
                    "en": d["title"],
                    "meta": f"{d.get('type_zh','')}/{d.get('damage_class','').split()[0]}/威{pw_raw}/先{prio}",
                    "hint": desc_line[:130],
                }
            )

    # 5. All Mechanics Docs
    mech_selected = [
        {
            "id": d["id"],
            "type": "Mechanics",
            "zh_name": d["zh_name"],
            "en": d["title"],
            "hint": d["base_text"][:160].replace("\n", " "),
        }
        for d in docs
        if d["entity_type"] == "Mechanics"
    ]

    # Clean old batch files
    for old in BATCH_DIR.glob("batch_*.json"):
        old.unlink()

    all_groups = [
        ("pkm", pkm_selected, 120),
        ("ab", ab_selected, 110),
        ("item", item_selected, 115),
        ("move", move_selected, 125),
        ("mech", mech_selected, 60),
    ]
    batch_idx = 0
    manifest: list[dict[str, Any]] = []
    for prefix, arr, bsize in all_groups:
        for sub in chunk_list(arr, bsize):
            batch_idx += 1
            fname = f"batch_{batch_idx:02d}_{prefix}.json"
            (BATCH_DIR / fname).write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest.append({"file": fname, "group": prefix, "count": len(sub)})

    print(
        f"Selected for slang/nickname LLM enrichment: "
        f"Pokemon={len(pkm_selected)}, Abilities={len(ab_selected)}, Items={len(item_selected)}, "
        f"Moves={len(move_selected)}, Mechanics={len(mech_selected)} | "
        f"Total={len(pkm_selected)+len(ab_selected)+len(item_selected)+len(move_selected)+len(mech_selected)} -> {len(manifest)} batches"
    )
    for m in manifest:
        print(f"  {m['file']:20s}: {m['count']} items")


if __name__ == "__main__":
    main()
