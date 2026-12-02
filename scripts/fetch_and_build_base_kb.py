#!/usr/bin/env python3
"""Fetch & merge authoritative Pokémon data from:
1. PokéAPI CSVs (BSD-3-Clause) — Gen 1-9 official zh-Hans/zh-Hant/ja/en names, stats, flavor texts, evolutions
2. Pokémon Showdown data (MIT) — competitive battle mechanics, alternate forms, competitive held items
3. 52Poké Wiki MediaWiki API (CC BY-NC-SA 3.0) — ~40 core Simplified Chinese battle mechanics guides

Outputs `data/pokemon_base_raw.json` (~2,550 clean bilingual documents) ready for Chinese nickname/slang enrichment.
Code License: PolyForm-Noncommercial-1.0.0
Data License: CC BY-NC-SA 3.0 (combined derivative text)
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "raw_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HDR = {"User-Agent": "PokemonBilingualRAG/1.0 (Non-Commercial Open Research; CC BY-NC-SA 3.0)"}

POKEAPI_CSV_BASE = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv"
POKEAPI_CSVS = [
    "pokemon_species.csv",
    "pokemon_species_names.csv",
    "pokemon_species_flavor_text.csv",
    "pokemon.csv",
    "pokemon_stats.csv",
    "pokemon_types.csv",
    "pokemon_abilities.csv",
    "pokemon_evolution.csv",
    "evolution_triggers.csv",
    "moves.csv",
    "move_names.csv",
    "move_flavor_text.csv",
    "abilities.csv",
    "ability_names.csv",
    "ability_flavor_text.csv",
    "items.csv",
    "item_names.csv",
    "item_flavor_text.csv",
    "item_categories.csv",
    "type_names.csv",
    "type_efficacy.csv",
    "natures.csv",
    "nature_names.csv",
    "stat_names.csv",
]

SHOWDOWN_FILES = {
    "pokedex.json": "https://play.pokemonshowdown.com/data/pokedex.json",
    "moves.json": "https://play.pokemonshowdown.com/data/moves.json",
    "abilities.js": "https://play.pokemonshowdown.com/data/abilities.js",
    "items.js": "https://play.pokemonshowdown.com/data/items.js",
    "text_moves.ts": "https://raw.githubusercontent.com/smogon/pokemon-showdown/master/data/text/moves.ts",
    "text_abilities.ts": "https://raw.githubusercontent.com/smogon/pokemon-showdown/master/data/text/abilities.ts",
    "text_items.ts": "https://raw.githubusercontent.com/smogon/pokemon-showdown/master/data/text/items.ts",
}

WIKI_52POKE_MECHANICS = [
    "属性相克表",
    "基础点数",
    "个体值",
    "性格",
    "种族值",
    "伤害",
    "同属性加成",
    "击中要害",
    "优先度",
    "能力变化",
    "天气",
    "场地",
    "异常状态",
    "状态变化",
    "中毒（状态）",
    "灼伤（状态）",
    "麻痹（状态）",
    "睡眠（状态）",
    "冰冻（状态）",
    "太晶化",
    "超级进化",
    "极巨化",
    "Ｚ招式",
    "物理招式",
    "特殊招式",
    "变化招式",
    "双打对战",
    "隐形岩",
    "撒菱",
    "毒菱",
    "黏黏网",
    "戏法空间",
    "顺风",
    "替身（状态）",
    "保护",
    "接触类招式",
    "声音的招式",
    "逃走",
    "蛋群",
    "异色宝可梦",
]

DAMAGE_CLASS_ZH = {"1": "变化 (Status)", "2": "物理 (Physical)", "3": "特殊 (Special)"}
STAT_ZH = {"1": "HP", "2": "攻击", "3": "防御", "4": "特攻", "5": "特防", "6": "速度"}


def to_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def fetch_cached(url: str, cache_name: str) -> bytes:
    p = CACHE_DIR / cache_name
    if p.exists() and p.stat().st_size > 0:
        return p.read_bytes()
    print(f"   -> downloading {cache_name}...", flush=True)
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    p.write_bytes(data)
    print(f"   <- cached {cache_name} ({len(data)/1024:.1f} KB)", flush=True)
    return data


def load_csv(name: str) -> list[dict[str, str]]:
    raw = fetch_cached(f"{POKEAPI_CSV_BASE}/{name}", f"pokeapi_{name}").decode("utf-8")
    return list(csv.DictReader(io.StringIO(raw)))


def parse_showdown_text_ts(ts_text: str) -> dict[str, dict[str, str]]:
    """Extract {id: {name, desc, shortDesc}} from Pokemon Showdown data/text/*.ts cleanly."""
    out: dict[str, dict[str, str]] = {}
    cur_id: str | None = None
    cur: dict[str, str] = {}
    for line in ts_text.splitlines():
        m_key = re.match(r"^\t([a-z0-9]+):\s*\{\s*$", line)
        if m_key:
            if cur_id and cur:
                out[cur_id] = cur
            cur_id = m_key.group(1)
            cur = {}
            continue
        if cur_id:
            if re.match(r"^\t\},?\s*$", line):
                out[cur_id] = cur
                cur_id = None
                cur = {}
                continue
            m_field = re.match(r'^\t\t(name|desc|shortDesc):\s*"((?:\\.|[^"\\])*)"', line)
            if m_field:
                val = m_field.group(2).replace('\\"', '"').replace("\\n", " ").replace("\\'", "'")
                cur[m_field.group(1)] = val
    if cur_id and cur:
        out[cur_id] = cur
    return out


def parse_showdown_items_ids(items_js: str) -> set[str]:
    """Extract competitive battle item IDs from play.pokemonshowdown.com/data/items.js."""
    return set(re.findall(r"[,{]([a-z0-9]+):\{id:\"[a-z0-9]+\",name:\"", items_js))


def clean_flavor(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\x0c", " ").replace("\n", " ")).strip()


def clean_52poke_wikitext(raw: str) -> str:
    txt = raw or ""
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
    txt = re.sub(r"<ref[^>]*>.*?</ref>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<ref[^>]*/?>", "", txt, flags=re.I)
    # Remove large navboxes / infoboxes / tables with nested braces iteratively
    # Preserve simple inline templates like {{m|十万伏特}}, {{a|威吓}}, {{p|皮卡丘}}, {{t|电}}, {{i|生命宝珠}}
    txt = re.sub(r"\{\{(?:m|a|p|t|i|type|ability|move|item|color2)\|([^|{}]+)(?:\|[^{}]*)?\}\}", r"\1", txt, flags=re.I)
    txt = re.sub(r"\{\{lang\|[^|{}]+\|([^{}]+)\}\}", r"\1", txt, flags=re.I)
    txt = re.sub(r"\{\{ruby\|([^|{}]+)\|[^{}]*\}\}", r"\1", txt, flags=re.I)
    # Strip remaining templates innermost-first
    for _ in range(10):
        new_txt = re.sub(r"\{\{[^{}]*\}\}", "", txt)
        if new_txt == txt:
            break
        txt = new_txt
    # Strip wiki tables
    txt = re.sub(r"\{\|.*?\|\}", "", txt, flags=re.S)
    # Convert [[Target|Display]] -> Display, [[Target]] -> Target
    txt = re.sub(r"\[\[(?:File|Image|文件|图像|Category|分类|ja|en|fr|de|es|it|ko):[^\]]*\]\]", "", txt, flags=re.I)
    txt = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"\[\[([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"'{2,5}", "", txt)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r"={2,6}\s*([^=]+?)\s*={2,6}", r"\n## \1\n", txt)
    # Cut trailing sections like 外部链接 / 参考资料 / 细节 / 动画中 / 漫画中
    txt = re.split(r"\n##\s*(?:外部链接|参考资料|相关链接|动画中|漫画中|集换式卡牌游戏|在其他语言中)", txt)[0]
    lines = [ln.strip() for ln in txt.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln and not ln.startswith("|") and not ln.startswith("!"))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def fetch_52poke_mechanics() -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / "52poke_mechanics_zh.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    # Fetch in small batches of 10 titles via MediaWiki API with variant=zh-cn & redirects=1
    for i in range(0, len(WIKI_52POKE_MECHANICS), 10):
        batch = WIKI_52POKE_MECHANICS[i : i + 10]
        params = {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "redirects": "1",
            "variant": "zh-cn",
            "titles": "|".join(batch),
            "format": "json",
            "formatversion": "2",
        }
        url = "https://wiki.52poke.com/api.php?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=HDR)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for pg in data.get("query", {}).get("pages", []):
            if pg.get("missing"):
                continue
            title = pg["title"]
            content = pg.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("content", "")
            body = clean_52poke_wikitext(content)
            if len(body) < 80:
                continue
            results.append(
                {
                    "title": title,
                    "body": body[:2200],
                    "source_url": "https://wiki.52poke.com/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                }
            )
        time.sleep(0.3)

    cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    print("1) Downloading & caching PokéAPI CSVs (parallel)...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {name: pool.submit(load_csv, name) for name in POKEAPI_CSVS}
        csvs = {name: fut.result() for name, fut in futs.items()}
    print(f"   Loaded {len(csvs)} PokéAPI CSV tables.", flush=True)

    print("2) Downloading & caching Pokémon Showdown data (parallel)...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        sfuts = {k: pool.submit(fetch_cached, u, f"showdown_{k}") for k, u in SHOWDOWN_FILES.items()}
        sd_raw = {k: fut.result() for k, fut in sfuts.items()}
    sd_pokedex: dict[str, Any] = json.loads(sd_raw["pokedex.json"].decode("utf-8"))
    sd_moves: dict[str, Any] = json.loads(sd_raw["moves.json"].decode("utf-8"))
    sd_text_moves = parse_showdown_text_ts(sd_raw["text_moves.ts"].decode("utf-8"))
    sd_text_abilities = parse_showdown_text_ts(sd_raw["text_abilities.ts"].decode("utf-8"))
    sd_text_items = parse_showdown_text_ts(sd_raw["text_items.ts"].decode("utf-8"))
    sd_item_ids = parse_showdown_items_ids(sd_raw["items.js"].decode("utf-8"))
    print(
        f"   Showdown: pokedex={len(sd_pokedex)}, moves={len(sd_moves)}, "
        f"text_moves={len(sd_text_moves)}, text_abilities={len(sd_text_abilities)}, text_items={len(sd_text_items)}, battle_items={len(sd_item_ids)}"
    )

    # Index helper tables
    # language IDs in PokeAPI: 1=ja-Hrkt, 9=en, 4=zh-Hant, 11=ja, 12=zh-Hans
    def index_names(rows: list[dict[str, str]], id_col: str) -> dict[str, dict[str, str]]:
        mp: dict[str, dict[str, str]] = {}
        lang_map = {"12": "zh_hans", "4": "zh_hant", "9": "en", "11": "ja", "1": "ja_hrkt"}
        for r in rows:
            lk = lang_map.get(r.get("local_language_id", ""))
            if lk:
                d = mp.setdefault(r[id_col], {})
                d[lk] = r.get("name", "").strip()
                if "genus" in r and r.get("genus") and lk == "zh_hans":
                    d["genus_zh"] = r["genus"].strip()
        return mp

    def index_latest_flavor(rows: list[dict[str, str]], id_col: str) -> dict[str, dict[str, str]]:
        # Keep the latest (highest version_group_id / version_id) zh-Hans and en flavor text
        best: dict[str, dict[str, tuple[int, str]]] = {}
        for r in rows:
            lid = r.get("language_id", "")
            if lid not in ("12", "4", "9"):
                continue
            vid = int(r.get("version_group_id") or r.get("version_id") or 0)
            txt = clean_flavor(r.get("flavor_text", ""))
            if not txt:
                continue
            slot = "zh_hans" if lid == "12" else ("zh_hant" if lid == "4" else "en")
            cur = best.setdefault(r[id_col], {}).get(slot)
            if cur is None or vid >= cur[0]:
                best[r[id_col]][slot] = (vid, txt)
        return {k: {sk: sv[1] for sk, sv in v.items()} for k, v in best.items()}

    type_names = index_names(csvs["type_names.csv"], "type_id")
    species_names = index_names(csvs["pokemon_species_names.csv"], "pokemon_species_id")
    move_names = index_names(csvs["move_names.csv"], "move_id")
    ability_names = index_names(csvs["ability_names.csv"], "ability_id")
    item_names = index_names(csvs["item_names.csv"], "item_id")
    nature_names = index_names(csvs["nature_names.csv"], "nature_id")

    species_flavor = index_latest_flavor(csvs["pokemon_species_flavor_text.csv"], "species_id")
    move_flavor = index_latest_flavor(csvs["move_flavor_text.csv"], "move_id")
    ability_flavor = index_latest_flavor(csvs["ability_flavor_text.csv"], "ability_id")
    item_flavor = index_latest_flavor(csvs["item_flavor_text.csv"], "item_id")

    # Map English type name -> Chinese type name
    en_type_to_zh: dict[str, str] = {}
    for tid, tinfo in type_names.items():
        if tinfo.get("en") and tinfo.get("zh_hans"):
            en_type_to_zh[tinfo["en"]] = tinfo["zh_hans"]

    # Default pokemon_id for each species_id (is_default == "1")
    species_default_pid: dict[str, str] = {}
    pid_to_species: dict[str, str] = {}
    for r in csvs["pokemon.csv"]:
        pid_to_species[r["id"]] = r["species_id"]
        if r.get("is_default") == "1":
            species_default_pid[r["species_id"]] = r["id"]

    pid_stats: dict[str, dict[str, int]] = {}
    for r in csvs["pokemon_stats.csv"]:
        pid_stats.setdefault(r["pokemon_id"], {})[r["stat_id"]] = int(r["base_stat"])

    pid_types: dict[str, list[str]] = {}
    for r in sorted(csvs["pokemon_types.csv"], key=lambda x: int(x["slot"])):
        pid_types.setdefault(r["pokemon_id"], []).append(r["type_id"])

    pid_abilities: dict[str, list[tuple[str, bool]]] = {}
    ability_holders: dict[str, list[str]] = {}
    for r in sorted(csvs["pokemon_abilities.csv"], key=lambda x: int(x["slot"])):
        pid = r["pokemon_id"]
        aid = r["ability_id"]
        is_hidden = r.get("is_hidden") == "1"
        pid_abilities.setdefault(pid, []).append((aid, is_hidden))
        sp_id = pid_to_species.get(pid)
        if sp_id and sp_id in species_names and species_default_pid.get(sp_id) == pid:
            zh_sp = species_names[sp_id].get("zh_hans") or species_names[sp_id].get("en", "")
            if zh_sp and zh_sp not in ability_holders.setdefault(aid, []):
                ability_holders[aid].append(zh_sp)

    # Evolution chain mapping
    species_by_id = {r["id"]: r for r in csvs["pokemon_species.csv"]}
    chain_members: dict[str, list[dict[str, str]]] = {}
    for r in csvs["pokemon_species.csv"]:
        chain_members.setdefault(r["evolution_chain_id"], []).append(r)

    # Showdown alternate forms grouped by National Dex num
    sd_forms_by_num: dict[int, list[dict[str, Any]]] = {}
    for _k, entry in sd_pokedex.items():
        num = entry.get("num", 0)
        if num > 0 and entry.get("forme"):
            sd_forms_by_num.setdefault(num, []).append(entry)

    docs: list[dict[str, Any]] = []

    # ---------------- A. 1,025 Pokémon Species ----------------
    for sp_row in sorted(csvs["pokemon_species.csv"], key=lambda x: int(x["id"])):
        sid = sp_row["id"]
        num = int(sid)
        names = species_names.get(sid, {})
        zh_name = names.get("zh_hans") or names.get("zh_hant") or names.get("en") or sp_row["identifier"]
        en_name = names.get("en") or sp_row["identifier"].title()
        ja_name = names.get("ja") or names.get("ja_hrkt") or ""
        zh_hant = names.get("zh_hant") or ""
        genus_zh = names.get("genus_zh") or ""
        gen_num = sp_row.get("generation_id", "")

        pid = species_default_pid.get(sid, sid)
        st = pid_stats.get(pid, {})
        hp, atk, df, spa, spd, spe = (st.get("1", 0), st.get("2", 0), st.get("3", 0), st.get("4", 0), st.get("5", 0), st.get("6", 0))
        bst = hp + atk + df + spa + spd + spe

        t_ids = pid_types.get(pid, [])
        types_zh = [type_names.get(t, {}).get("zh_hans", "") for t in t_ids]
        types_en = [type_names.get(t, {}).get("en", "") for t in t_ids]
        type_str = " / ".join(f"{z}({e})" for z, e in zip(types_zh, types_en) if z)

        ab_bits: list[str] = []
        for aid, is_hid in pid_abilities.get(pid, []):
            an = ability_names.get(aid, {})
            az = an.get("zh_hans") or an.get("en", "")
            ae = an.get("en", "")
            tag = "（隐藏特性）" if is_hid else ""
            ab_bits.append(f"{az}({ae}){tag}")

        # Evolution summary
        chain = sorted(chain_members.get(sp_row["evolution_chain_id"], []), key=lambda x: int(x["id"]))
        evo_names = [
            f"#{int(c['id']):04d} {species_names.get(c['id'], {}).get('zh_hans', c['identifier'])}"
            for c in chain
        ]
        evo_str = " → ".join(evo_names) if len(evo_names) > 1 else "无进化链（单阶段）"

        # Alternate forms (Mega, Regional, Gmax, Formes) from Showdown
        forms = sd_forms_by_num.get(num, [])
        form_lines: list[str] = []
        for fm in forms[:6]:
            fname = fm.get("name", "")
            ftypes = "/".join(en_type_to_zh.get(t, t) for t in fm.get("types", []))
            fbs = fm.get("baseStats", {})
            fbst = sum(fbs.values())
            fabs = ", ".join(fm.get("abilities", {}).values())
            form_lines.append(
                f"  - {fname}：属性 {ftypes} | 种族值总和 {fbst} (HP {fbs.get('hp')}/攻 {fbs.get('atk')}/防 {fbs.get('def')}/特攻 {fbs.get('spa')}/特防 {fbs.get('spd')}/速 {fbs.get('spe')}) | 特性 {fabs}"
            )

        fl = species_flavor.get(sid, {})
        zh_desc = fl.get("zh_hans") or fl.get("zh_hant") or ""
        en_desc = fl.get("en") or ""

        flags = []
        if sp_row.get("is_legendary") == "1":
            flags.append("传说宝可梦")
        if sp_row.get("is_mythical") == "1":
            flags.append("幻之宝可梦")
        if sp_row.get("is_baby") == "1":
            flags.append("幼年宝可梦")

        lines = [
            f"# #{num:04d} {zh_name} ({en_name})",
            f"- 类别: 宝可梦 (Pokémon) | 第{gen_num}世代" + (f" | {'、'.join(flags)}" if flags else ""),
            f"- 官方译名: 简中 {zh_name}" + (f" / 繁中 {zh_hant}" if zh_hant and zh_hant != zh_name else "") + (f" / 日文 {ja_name}" if ja_name else "") + f" / 英文 {en_name}",
        ]
        if genus_zh:
            lines.append(f"- 分类: {genus_zh}")
        lines.append(f"- 属性: {type_str}")
        lines.append(f"- 特性: {'、'.join(ab_bits)}")
        lines.append(f"- 种族值 (BST={bst}): HP {hp} / 攻击 {atk} / 防御 {df} / 特攻 {spa} / 特防 {spd} / 速度 {spe}")
        lines.append(f"- 进化家族: {evo_str}")
        if form_lines:
            lines.append("- 其他形态 / 地区形态 / Mega:")
            lines.extend(form_lines)
        if zh_desc:
            lines.append(f"- 图鉴介绍: {zh_desc}")
        if en_desc:
            lines.append(f"- Pokédex (EN): {en_desc}")

        source_url = "https://wiki.52poke.com/wiki/" + urllib.parse.quote(zh_name)
        docs.append(
            {
                "id": f"pokemon:{num:04d}:{to_id(en_name)}",
                "entity_type": "Pokemon",
                "dex_num": num,
                "generation": int(gen_num) if gen_num.isdigit() else 0,
                "title": en_name,
                "zh_name": zh_name,
                "ja_name": ja_name,
                "zh_hant": zh_hant,
                "bst": bst,
                "types_zh": types_zh,
                "abilities_zh": [ability_names.get(a, {}).get("zh_hans", "") for a, _ in pid_abilities.get(pid, [])],
                "base_text": "\n".join(lines),
                "source_url": source_url,
            }
        )

    # ---------------- B. ~919 Main-Series Moves ----------------
    move_count = 0
    for mr in sorted(csvs["moves.csv"], key=lambda x: int(x["id"])):
        mid = int(mr["id"])
        if mid >= 10000:  # skip Shadow / Pokéstar Studios non-main moves
            continue
        names = move_names.get(str(mid), {})
        en_name = names.get("en") or mr["identifier"].replace("-", " ").title()
        zh_name = names.get("zh_hans") or names.get("zh_hant") or en_name
        ja_name = names.get("ja") or names.get("ja_hrkt") or ""
        t_zh = type_names.get(mr["type_id"], {}).get("zh_hans", "")
        t_en = type_names.get(mr["type_id"], {}).get("en", "")
        dmg_cls = DAMAGE_CLASS_ZH.get(mr["damage_class_id"], "")
        power = mr["power"] or "—"
        acc = f"{mr['accuracy']}%" if mr["accuracy"] else "必中/—"
        pp = mr["pp"] or "—"
        prio = int(mr["priority"] or 0)
        prio_str = f"{prio:+d}" if prio != 0 else "0"

        fl = move_flavor.get(str(mid), {})
        zh_desc = fl.get("zh_hans") or fl.get("zh_hant") or ""
        sd_key = to_id(en_name)
        sd_t = sd_text_moves.get(sd_key, {})
        sd_desc = sd_t.get("desc") or sd_t.get("shortDesc") or fl.get("en") or ""

        lines = [
            f"# {zh_name} ({en_name}) — 招式",
            f"- 类别: 招式 (Move) | 第{mr['generation_id']}世代",
            f"- 译名: 简中 {zh_name}" + (f" / 日文 {ja_name}" if ja_name else "") + f" / 英文 {en_name}",
            f"- 属性与分类: {t_zh}({t_en}) | {dmg_cls}",
            f"- 数值: 威力 {power} | 命中 {acc} | PP {pp} | 先制度 {prio_str}",
        ]
        if zh_desc:
            lines.append(f"- 官方中文说明: {zh_desc}")
        if sd_desc:
            lines.append(f"- 对战机制详解 (EN): {sd_desc}")

        move_count += 1
        docs.append(
            {
                "id": f"move:{mid:04d}:{sd_key}",
                "entity_type": "Move",
                "generation": int(mr["generation_id"]) if mr["generation_id"].isdigit() else 0,
                "title": en_name,
                "zh_name": zh_name,
                "ja_name": ja_name,
                "type_zh": t_zh,
                "damage_class": dmg_cls,
                "power": power,
                "priority": prio,
                "base_text": "\n".join(lines),
                "source_url": "https://wiki.52poke.com/wiki/" + urllib.parse.quote(f"{zh_name}（招式）"),
            }
        )

    # ---------------- C. ~310 Main-Series Abilities ----------------
    ab_count = 0
    for ar in sorted(csvs["abilities.csv"], key=lambda x: int(x["id"])):
        aid = int(ar["id"])
        if ar.get("is_main_series") != "1" or aid >= 10000:
            continue
        names = ability_names.get(str(aid), {})
        en_name = names.get("en") or ar["identifier"].replace("-", " ").title()
        zh_name = names.get("zh_hans") or names.get("zh_hant") or en_name
        ja_name = names.get("ja") or names.get("ja_hrkt") or ""
        fl = ability_flavor.get(str(aid), {})
        zh_desc = fl.get("zh_hans") or fl.get("zh_hant") or ""
        sd_key = to_id(en_name)
        sd_t = sd_text_abilities.get(sd_key, {})
        sd_desc = sd_t.get("desc") or sd_t.get("shortDesc") or fl.get("en") or ""
        holders = ability_holders.get(str(aid), [])

        lines = [
            f"# {zh_name} ({en_name}) — 特性",
            f"- 类别: 特性 (Ability) | 第{ar['generation_id']}世代",
            f"- 译名: 简中 {zh_name}" + (f" / 日文 {ja_name}" if ja_name else "") + f" / 英文 {en_name}",
        ]
        if zh_desc:
            lines.append(f"- 官方中文说明: {zh_desc}")
        if sd_desc:
            lines.append(f"- 对战机制详解 (EN): {sd_desc}")
        if holders:
            lines.append(f"- 代表宝可梦: {'、'.join(holders[:12])}" + (f" 等共{len(holders)}种" if len(holders) > 12 else ""))

        ab_count += 1
        docs.append(
            {
                "id": f"ability:{aid:04d}:{sd_key}",
                "entity_type": "Ability",
                "generation": int(ar["generation_id"]) if ar["generation_id"].isdigit() else 0,
                "title": en_name,
                "zh_name": zh_name,
                "ja_name": ja_name,
                "holders_sample": holders[:6],
                "base_text": "\n".join(lines),
                "source_url": "https://wiki.52poke.com/wiki/" + urllib.parse.quote(f"{zh_name}（特性）"),
            }
        )

    # ---------------- D. Core Competitive Battle Items (matched to Showdown items) ----------------
    # Filter PokeAPI items to those present in Pokemon Showdown battle items (held items, berries, mega stones, plates, orbs, etc.)
    item_count = 0
    seen_item_keys: set[str] = set()
    for ir in sorted(csvs["items.csv"], key=lambda x: int(x["id"])):
        iid = ir["id"]
        names = item_names.get(iid, {})
        en_name = names.get("en") or ir["identifier"].replace("-", " ").title()
        sd_key = to_id(en_name)
        if sd_key not in sd_item_ids and sd_key not in sd_text_items:
            continue
        if sd_key in seen_item_keys:
            continue
        seen_item_keys.add(sd_key)
        zh_name = names.get("zh_hans") or names.get("zh_hant") or en_name
        ja_name = names.get("ja") or names.get("ja_hrkt") or ""
        fl = item_flavor.get(iid, {})
        zh_desc = fl.get("zh_hans") or fl.get("zh_hant") or ""
        sd_t = sd_text_items.get(sd_key, {})
        sd_desc = sd_t.get("desc") or sd_t.get("shortDesc") or fl.get("en") or ""
        if not zh_desc and not sd_desc:
            continue

        lines = [
            f"# {zh_name} ({en_name}) — 对战道具",
            f"- 类别: 对战道具 (Battle Item)",
            f"- 译名: 简中 {zh_name}" + (f" / 日文 {ja_name}" if ja_name else "") + f" / 英文 {en_name}",
        ]
        if zh_desc:
            lines.append(f"- 官方中文说明: {zh_desc}")
        if sd_desc:
            lines.append(f"- 对战效果详解 (EN): {sd_desc}")

        item_count += 1
        docs.append(
            {
                "id": f"item:{int(iid):04d}:{sd_key}",
                "entity_type": "Item",
                "title": en_name,
                "zh_name": zh_name,
                "ja_name": ja_name,
                "base_text": "\n".join(lines),
                "source_url": "https://wiki.52poke.com/wiki/" + urllib.parse.quote(zh_name),
            }
        )

    # ---------------- E. Structured Type Chart + 25 Natures Table + ~40 52Poké Mechanics ----------------
    # E1: Exact 18x18 Type Effectiveness Chart (computed from PokeAPI type_efficacy.csv)
    eff_by_atk: dict[str, dict[str, list[str]]] = {}
    for r in csvs["type_efficacy.csv"]:
        atk_id = r["damage_type_id"]
        def_id = r["target_type_id"]
        if int(atk_id) > 18 or int(def_id) > 18:
            continue
        fac = int(r["damage_factor"])
        def_zh = type_names.get(def_id, {}).get("zh_hans", "")
        if fac == 200:
            eff_by_atk.setdefault(atk_id, {}).setdefault("2x", []).append(def_zh)
        elif fac == 50:
            eff_by_atk.setdefault(atk_id, {}).setdefault("0.5x", []).append(def_zh)
        elif fac == 0:
            eff_by_atk.setdefault(atk_id, {}).setdefault("0x", []).append(def_zh)

    tc_lines = [
        "# 宝可梦 18 属性相克表 (Type Effectiveness Chart)",
        "- 类别: 核心对战机制 (Mechanics)",
        "- 别名/黑话: 属性克制表、属性克制、弱点表、盲点、四倍弱点、免疫属性",
        "- 说明: 列出全部 18 种属性作为攻击方时的 2倍效果绝佳、0.5倍效果不好、0倍无效关系（双属性防御方相乘，最高 4倍弱点 / 0.25倍抗性）。",
        "",
    ]
    for tid_int in range(1, 19):
        tid = str(tid_int)
        tz = type_names[tid]["zh_hans"]
        te = type_names[tid]["en"]
        e = eff_by_atk.get(tid, {})
        tc_lines.append(
            f"- **{tz}({te})系攻击**: 2×克制 [{'、'.join(e.get('2x', [])) or '无'}] | 0.5×微弱 [{'、'.join(e.get('0.5x', [])) or '无'}] | 0×无效 [{'、'.join(e.get('0x', [])) or '无'}]"
        )
    docs.append(
        {
            "id": "mech:type_chart_18x18",
            "entity_type": "Mechanics",
            "title": "Type Effectiveness Chart",
            "zh_name": "18属性相克表",
            "base_text": "\n".join(tc_lines),
            "source_url": "https://wiki.52poke.com/wiki/%E5%B1%9E%E6%80%A7%E7%9B%B8%E5%85%8B%E8%A1%A8",
        }
    )

    # E2: Exact 25 Natures Table (computed from PokeAPI natures.csv)
    nat_lines = [
        "# 宝可梦 25 种性格修正表 (Natures Table)",
        "- 类别: 核心对战机制 (Mechanics)",
        "- 别名/黑话: 性格表、固执、爽朗、内敛、胆小、大胆、温和、冷静、勇敢、悠闲、自大、薄荷、性格修正",
        "- 说明: 每种非平衡性格使一项能力 +10%（红字），另一项能力 -10%（蓝字）。常用对战性格：固执(+攻-特攻)、爽朗(+速-特攻)、内敛(+特攻-攻)、胆小(+速-攻)、大胆(+防-攻)、温和(+特防-攻)、慎重(+特防-特攻)、淘气(+防-特攻)、勇敢(+攻-速)、冷静(+特攻-速)。",
        "",
    ]
    for nr in sorted(csvs["natures.csv"], key=lambda x: int(x["id"])):
        nid = nr["id"]
        nz = nature_names.get(nid, {}).get("zh_hans", nr["identifier"])
        ne = nature_names.get(nid, {}).get("en", nr["identifier"].title())
        inc = STAT_ZH.get(nr["increased_stat_id"], "")
        dec = STAT_ZH.get(nr["decreased_stat_id"], "")
        if inc == dec:
            nat_lines.append(f"- **{nz} ({ne})**: 无能力修正（平衡性格）")
        else:
            nat_lines.append(f"- **{nz} ({ne})**: {inc} +10% / {dec} -10%")
    docs.append(
        {
            "id": "mech:natures_25",
            "entity_type": "Mechanics",
            "title": "Natures Table",
            "zh_name": "25种性格修正表",
            "base_text": "\n".join(nat_lines),
            "source_url": "https://wiki.52poke.com/wiki/%E6%80%A7%E6%A0%BC",
        }
    )

    # E3: ~40 Core Simplified Chinese Mechanics Pages from 52Poké Wiki
    print("3) Fetching ~40 core Simplified Chinese battle mechanics from 52Poké Wiki...")
    mech_pages = fetch_52poke_mechanics()
    for idx, mp in enumerate(mech_pages, 1):
        docs.append(
            {
                "id": f"mech:52poke:{idx:03d}",
                "entity_type": "Mechanics",
                "title": mp["title"],
                "zh_name": mp["title"],
                "base_text": f"# {mp['title']} — 宝可梦对战与游戏机制\n- 类别: 核心对战机制 (Mechanics)\n\n{mp['body']}",
                "source_url": mp["source_url"],
            }
        )

    out_path = DATA_DIR / "pokemon_base_raw.json"
    out_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary stats
    by_type: dict[str, int] = {}
    for d in docs:
        by_type[d["entity_type"]] = by_type.get(d["entity_type"], 0) + 1
    print(f"\nDONE! Built {len(docs)} base bilingual Pokémon RAG docs -> {out_path}")
    print("Breakdown:", by_type)


if __name__ == "__main__":
    main()
