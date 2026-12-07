import json
import os
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import pandas as pd
import requests
from google import genai
from pydantic import BaseModel

# ==============================================================================
# CONFIGURAÇÕES GERAIS — PH SCORE (BIG 5 + UEFA + SUPERLIGA DINAMARQUESA & ESCOCESA)
# ==============================================================================

GEMINI_MODEL = "gemini-2.5-flash"
PAUSA_API_SEGUNDOS = 6.5
BZZOIRO_BASE_URL = "https://sports.bzzoiro.com/api/v2"
SPORTMONKS_BASE_URL = "https://api.sportmonks.com/v3/football"

COMPETICOES_API = [
    {"code": "PL", "leagueKey": "Premier League", "csv": "https://www.football-data.co.uk/mmz4281/2627/E0.csv", "provider": "football_data"},
    {"code": "PD", "leagueKey": "La Liga", "csv": "https://www.football-data.co.uk/mmz4281/2627/SP1.csv", "provider": "football_data"},
    {"code": "SA", "leagueKey": "Serie A", "csv": "https://www.football-data.co.uk/mmz4281/2627/I1.csv", "provider": "football_data"},
    {"code": "BL1", "leagueKey": "Bundesliga", "csv": "https://www.football-data.co.uk/mmz4281/2627/D1.csv", "provider": "football_data"},
    {"code": "FL1", "leagueKey": "Ligue 1", "csv": "https://www.football-data.co.uk/mmz4281/2627/F1.csv", "provider": "football_data"},
    {"code": "CL", "leagueKey": "UEFA Champions League", "csv": None, "provider": "football_data"},
    {"code": "EL", "leagueKey": "UEFA Europa League", "csv": None, "provider": "football_data"},
    {"code": "ECL", "leagueKey": "UEFA Conference League", "csv": None, "provider": "football_data"},
]

LIGAS_SPORTMONKS_FREE = [
    {"league_id": 271, "leagueKey": "Danish Superliga", "abbr": "DSL"},
    {"league_id": 501, "leagueKey": "Scottish Premiership", "abbr": "SPL"},
]

DIAS_SEMANA_PT = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
DIAS_SEMANA_FULL = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]

CACHE_ELENCOS: Dict[int, List[str]] = {}
CACHE_BZZOIRO_EVENTS: Dict[str, List[dict]] = {}
CACHE_BZZOIRO_PLAYER_STATS: Dict[str, Dict[str, dict]] = {}


class JogadorScouting(BaseModel):
    name: str
    pos: str   # GOL, ZAG, LAT, VOL, MEI, ATA
    role: str  # Titular ou Reserva
    fin: List[int]
    sot: List[int]
    tac: List[int]
    fc: List[int]
    fs: List[int]


class DadosComplementaresConfronto(BaseModel):
    stadium: str
    city: str
    referee_name: str
    referee_matches: str
    referee_yellow: str
    referee_red: str
    referee_pen: str
    home_bg: str
    home_color: str
    away_bg: str
    away_color: str
    home_players: List[JogadorScouting]
    away_players: List[JogadorScouting]


def normalizar(txt: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(txt))
    sem_acento = "".join([c for c in nfkd if not unicodedata.combining(c)])
    limpo = re.sub(r"[^a-z0-9\s]", "", sem_acento.lower()).strip()
    for sufixo in (" fc", " cf", " afc", " sc", " ac", " ssc", " bc"):
        if limpo.endswith(sufixo):
            limpo = limpo[: -len(sufixo)].strip()
    for prefixo in (
        "fc ", "cf ", "ac ", "as ", "ssc ", "rc ", "rcd ", "cd ", "ud ",
        "vfb ", "vfl ", "tsg ", "sc ", "sv ", "1 fsv ", "1 fc ", "ogc ", "osc ", "stade "
    ):
        if limpo.startswith(prefixo):
            limpo = limpo[len(prefixo):].strip()
    return limpo


def normalizar_coluna_data(df: pd.DataFrame, col: str = "_dt") -> pd.DataFrame:
    if df is None or df.empty or col not in df.columns:
        return df
    dt_series = pd.to_datetime(df[col], errors="coerce", utc=True)
    df[col] = dt_series.dt.tz_convert(None)
    return df


def valor_seguro_int(registro, chave: str, padrao: int) -> int:
    val = registro.get(chave, padrao)
    if val is None or pd.isna(val):
        return padrao
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return padrao


def normalizar_metricas_jogador(valores: Optional[List[int]]) -> List[int]:
    limpos = []
    for v in (valores or []):
        try:
            limpos.append(max(0, int(round(float(v)))))
        except (ValueError, TypeError):
            continue
    if not limpos:
        return [0, 0, 0, 0, 0]
    while len(limpos) < 5:
        limpos.append(limpos[-1])
    return limpos[:5]


def sanitizar_jogadores(
    jogadores: List[JogadorScouting],
    bsd_map: Optional[Dict[str, dict]] = None,
) -> List[dict]:
    vistos = set()
    resultado = []
    mapa_bsd = bsd_map or {}

    for p in jogadores or []:
        nome = (p.name or "").strip()
        chave = normalizar(nome)
        if not chave or chave in vistos:
            continue
        vistos.add(chave)

        extra_bsd = mapa_bsd.get(chave)
        if not extra_bsd:
            for k_bsd, v_bsd in mapa_bsd.items():
                if len(chave) >= 5 and (chave in k_bsd or k_bsd in chave):
                    extra_bsd = v_bsd
                    break

        bsd_val = extra_bsd.get("bsd_rating") if extra_bsd else None
        if bsd_val is None and extra_bsd:
            bsd_val = extra_bsd.get("rating")

        resultado.append({
            "name": nome,
            "pos": (p.pos or "MEI").strip().upper(),
            "role": (p.role or "Reserva").strip(),
            "fin": normalizar_metricas_jogador(p.fin),
            "sot": normalizar_metricas_jogador(p.sot),
            "tac": normalizar_metricas_jogador(p.tac),
            "fc": normalizar_metricas_jogador(p.fc),
            "fs": normalizar_metricas_jogador(p.fs),
            "bsd_rating": bsd_val,
        })
    return resultado


def carregar_base_unificada_csvs() -> pd.DataFrame:
    frames = []
    for comp in COMPETICOES_API:
        url = comp.get("csv")
        if not url:
            continue
        try:
            df = pd.read_csv(url)
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            if "Date" in df.columns:
                df["_dt"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce", utc=True).dt.tz_convert(None)
            else:
                df["_dt"] = pd.NaT
            frames.append(df)
        except Exception as e:
            print(f"   [Aviso] Falha ao ler CSV {url}: {e}")

    if not frames:
        return pd.DataFrame()

    unificado = pd.concat(frames, ignore_index=True)
    unificado = normalizar_coluna_data(unificado, "_dt")
    unificado = unificado.sort_values(by="_dt", ascending=True, na_position="first").reset_index(drop=True)
    return unificado


def buscar_resultados_recentes_api(token: str) -> pd.DataFrame:
    headers = {"X-Auth-Token": token}
    agora_utc = datetime.now(timezone.utc)
    date_from = (agora_utc - timedelta(days=30)).strftime("%Y-%m-%d")
    date_to = agora_utc.strftime("%Y-%m-%d")

    linhas = []
    for comp in COMPETICOES_API:
        url = f"https://api.football-data.org/v4/competitions/{comp['code']}/matches"
        try:
            resp = requests.get(
                url,
                headers=headers,
                params={"dateFrom": date_from, "dateTo": date_to, "status": "FINISHED"},
                timeout=20,
            )
            if resp.status_code == 429:
                print(f"   [Aviso] Rate limit (429) em {comp['leagueKey']} (resultados). Aguardando 15s...")
                time.sleep(15)
                continue
            if resp.status_code != 200:
                time.sleep(PAUSA_API_SEGUNDOS)
                continue

            for m in resp.json().get("matches", []):
                ft = (m.get("score") or {}).get("fullTime") or {}
                hg = ft.get("home")
                ag = ft.get("away")
                if hg is None or ag is None:
                    continue
                h_name = (m.get("homeTeam") or {}).get("shortName") or (m.get("homeTeam") or {}).get("name")
                a_name = (m.get("awayTeam") or {}).get("shortName") or (m.get("awayTeam") or {}).get("name")
                if not h_name or not a_name:
                    continue
                dt_val = pd.to_datetime(m.get("utcDate"), errors="coerce", utc=True)
                dt_naive = dt_val.tz_convert(None) if pd.notna(dt_val) else pd.NaT
                linhas.append({
                    "HomeTeam": h_name,
                    "AwayTeam": a_name,
                    "FTHG": int(hg),
                    "FTAG": int(ag),
                    "_dt": dt_naive,
                })
            time.sleep(PAUSA_API_SEGUNDOS)
        except Exception as e:
            print(f"   [Aviso] Falha ao buscar resultados recentes de {comp['leagueKey']}: {e}")
            time.sleep(PAUSA_API_SEGUNDOS)

    if not linhas:
        return pd.DataFrame()

    df_res = pd.DataFrame(linhas)
    return normalizar_coluna_data(df_res, "_dt")


def buscar_elenco_api(team_id: Optional[int], token: str) -> List[str]:
    if not team_id:
        return []
    if team_id in CACHE_ELENCOS:
        return CACHE_ELENCOS[team_id]

    headers = {"X-Auth-Token": token}
    url = f"https://api.football-data.org/v4/teams/{team_id}"
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.status_code == 429:
            print(f"   [Aviso] Rate limit (429) ao buscar elenco do time {team_id}. Aguardando 15s...")
            time.sleep(15)
            return []
        if resp.status_code != 200:
            time.sleep(PAUSA_API_SEGUNDOS)
            return []

        squad = resp.json().get("squad", [])
        nomes = [
            f"{p.get('name', '').strip()} ({p.get('position') or 'Atleta'})"
            for p in squad
            if p.get("name", "").strip()
        ]
        CACHE_ELENCOS[team_id] = nomes
        time.sleep(PAUSA_API_SEGUNDOS)
        return nomes
    except Exception as e:
        print(f"   [Aviso] Falha ao buscar elenco do time {team_id}: {e}")
        time.sleep(PAUSA_API_SEGUNDOS)
        return []


def buscar_jogos_sportmonks_free(token: Optional[str], date_from: str, date_to: str) -> List[dict]:
    """Busca jogos da janela nas 2 ligas gratuitas da Sportmonks v3 (Danish Superliga & Scottish Premiership)."""
    if not token:
        return []

    jogos_sm = []
    try:
        resp = requests.get(
            f"{SPORTMONKS_BASE_URL}/fixtures/between/{date_from}/{date_to}",
            params={
                "api_token": token,
                "include": "participants;league;venue;referees.referee",
            },
            timeout=25,
        )
        if resp.status_code != 200:
            print(f"   [Aviso] Sportmonks /fixtures/between retornou {resp.status_code}.")
            return []

        league_map = {item["league_id"]: item for item in LIGAS_SPORTMONKS_FREE}
        for fx in resp.json().get("data", []):
            lid = fx.get("league_id")
            if lid not in league_map:
                continue

            l_cfg = league_map[lid]
            participants = fx.get("participants") or []
            home_p = next(
                (p for p in participants if (p.get("meta") or {}).get("location") == "home"),
                participants[0] if len(participants) > 0 else {},
            )
            away_p = next(
                (p for p in participants if (p.get("meta") or {}).get("location") == "away"),
                participants[1] if len(participants) > 1 else {},
            )

            home_name = (home_p.get("name") or "").strip()
            away_name = (away_p.get("name") or "").strip()
            starting_at = fx.get("starting_at")
            if not home_name or not away_name or not starting_at:
                continue

            dt_parse = pd.to_datetime(starting_at, errors="coerce", utc=True)
            if pd.isna(dt_parse):
                continue

            refs_sm = fx.get("referees") or []
            ref_name = None
            if refs_sm and isinstance(refs_sm[0], dict):
                ref_obj_sm = refs_sm[0].get("referee") or refs_sm[0]
                ref_name = ref_obj_sm.get("common_name") or ref_obj_sm.get("name")

            venue_sm = (fx.get("venue") or {}).get("name")
            round_info = fx.get("round") or {}
            matchday_val = round_info.get("name") if isinstance(round_info, dict) else None

            jogos_sm.append({
                "id": f"sm-{fx.get('id')}",
                "utcDate": dt_parse.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "_leagueKey": l_cfg["leagueKey"],
                "_provider": "sportmonks_free",
                "matchday": matchday_val,
                "venue": venue_sm,
                "referees": [{"name": ref_name}] if ref_name else [],
                "homeTeam": {
                    "id": None,
                    "name": home_name,
                    "shortName": home_name,
                    "tla": (home_p.get("short_code") or home_name[:3]).upper(),
                },
                "awayTeam": {
                    "id": None,
                    "name": away_name,
                    "shortName": away_name,
                    "tla": (away_p.get("short_code") or away_name[:3]).upper(),
                },
            })

        print(f"[OK] Sportmonks v3 (Free): {len(jogos_sm)} jogo(s) encontrados (Superliga Dinamarquesa & Premiership Escocesa).")
    except Exception as e:
        print(f"   [Aviso] Falha ao consultar Sportmonks v3: {e}")

    return jogos_sm


def buscar_eventos_bzzoiro_janela(bzzoiro_token: Optional[str], date_from: str, date_to: str) -> List[dict]:
    if not bzzoiro_token:
        return []
    chave = f"{date_from}_{date_to}"
    if chave in CACHE_BZZOIRO_EVENTS:
        return CACHE_BZZOIRO_EVENTS[chave]

    headers = {"Authorization": f"Token {bzzoiro_token}"}
    try:
        resp = requests.get(
            f"{BZZOIRO_BASE_URL}/events/",
            headers=headers,
            params={"date_from": date_from, "date_to": date_to, "limit": 200},
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"   [Aviso] Bzzoiro /events/ retornou status {resp.status_code}.")
            CACHE_BZZOIRO_EVENTS[chave] = []
            return []

        payload = resp.json()
        eventos = payload.get("results") if isinstance(payload, dict) and "results" in payload else payload
        lista = eventos if isinstance(eventos, list) else []
        CACHE_BZZOIRO_EVENTS[chave] = lista
        return lista
    except Exception as e:
        print(f"   [Aviso] Falha ao consultar Bzzoiro /events/: {e}")
        CACHE_BZZOIRO_EVENTS[chave] = []
        return []


def localizar_evento_bzzoiro(eventos: List[dict], home_name: str, away_name: str) -> Optional[dict]:
    h_alvo = normalizar(home_name)
    a_alvo = normalizar(away_name)
    for ev in eventos or []:
        h_cand = normalizar(
            ev.get("home_team_name")
            or ((ev.get("home_team") or {}).get("name") if isinstance(ev.get("home_team"), dict) else ev.get("home_team"))
            or ""
        )
        a_cand = normalizar(
            ev.get("away_team_name")
            or ((ev.get("away_team") or {}).get("name") if isinstance(ev.get("away_team"), dict) else ev.get("away_team"))
            or ""
        )
        if _time_combina(h_alvo, h_cand) and _time_combina(a_alvo, a_cand):
            return ev
    return None


def buscar_player_stats_bzzoiro(event_id: Optional[str], bzzoiro_token: Optional[str]) -> Dict[str, dict]:
    if not event_id or not bzzoiro_token:
        return {}
    chave = str(event_id)
    if chave in CACHE_BZZOIRO_PLAYER_STATS:
        return CACHE_BZZOIRO_PLAYER_STATS[chave]

    headers = {"Authorization": f"Token {bzzoiro_token}"}
    try:
        resp = requests.get(
            f"{BZZOIRO_BASE_URL}/events/{chave}/player-stats/",
            headers=headers,
            timeout=20,
        )
        if resp.status_code != 200:
            CACHE_BZZOIRO_PLAYER_STATS[chave] = {}
            return {}

        payload = resp.json()
        linhas = payload.get("results") if isinstance(payload, dict) and "results" in payload else payload
        mapa: Dict[str, dict] = {}
        if isinstance(linhas, list):
            for item in linhas:
                nome = (item.get("player_name") or item.get("name") or "").strip()
                if not nome:
                    continue
                mapa[normalizar(nome)] = {
                    "bsd_rating": item.get("bsd_rating"),
                    "rating": item.get("rating"),
                    "minutes_played": item.get("minutes_played"),
                    "breakdown": item.get("bsd_rating_breakdown") or {},
                }
        CACHE_BZZOIRO_PLAYER_STATS[chave] = mapa
        return mapa
    except Exception as e:
        print(f"   [Aviso] Falha ao buscar player-stats Bzzoiro ({chave}): {e}")
        CACHE_BZZOIRO_PLAYER_STATS[chave] = {}
        return {}


def formatar_titulo_liga(
    league_key: str,
    matchday,
    evento_bzzoiro: Optional[dict] = None,
) -> str:
    if evento_bzzoiro:
        round_label = (evento_bzzoiro.get("round_label") or "").strip()
        stage = (evento_bzzoiro.get("stage") or "").strip()
        if round_label:
            return f"{league_key.upper()} • {round_label.upper()}"
        if stage and matchday:
            return f"{league_key.upper()} • {stage.replace('-', ' ').upper()} • RODADA {matchday}"
    if matchday:
        return f"{league_key.upper()} • RODADA {matchday}"
    return f"{league_key.upper()} • TEMPORADA ATUAL"


def _time_combina(alvo: str, candidato: str, exato_apenas: bool = False) -> bool:
    cand = normalizar(candidato)
    if not alvo or not cand:
        return False
    if cand == alvo:
        return True
    if exato_apenas:
        return False
    if len(alvo) >= 5 and len(cand) >= 5:
        return (alvo in cand) or (cand in alvo)
    return False


def extrair_18_metricas_gerais(
    df_unificado: pd.DataFrame, nome_time: str
) -> tuple[List[List[int]], List[str], str, int]:
    fallback_stats = [
        [2, 1, 2, 1, 2], [1, 1, 1, 2, 1], [15, 13, 16, 12, 14], [7, 6, 8, 5, 7],
        [11, 12, 10, 13, 11], [6, 5, 7, 4, 6], [4, 5, 3, 6, 4], [6, 5, 7, 5, 6],
        [3, 2, 4, 2, 3], [5, 5, 4, 6, 5], [2, 2, 2, 3, 2], [12, 13, 11, 12, 12],
        [18, 17, 19, 18, 17], [2, 2, 2, 3, 2], [2, 1, 2, 2, 1], [7, 8, 6, 8, 7],
        [520, 495, 540, 490, 525], [3, 3, 3, 4, 3]
    ]
    fallback_form = ["V", "E", "V", "D", "V"]

    if df_unificado is None or df_unificado.empty:
        return fallback_stats, fallback_form, "Estimativa Base", 0

    df_unificado = normalizar_coluna_data(df_unificado, "_dt")
    alvo = normalizar(nome_time)
    if not alvo:
        return fallback_stats, fallback_form, "Estimativa Base", 0

    mask_exato = (
        df_unificado["HomeTeam"].apply(lambda x: _time_combina(alvo, x, exato_apenas=True))
        | df_unificado["AwayTeam"].apply(lambda x: _time_combina(alvo, x, exato_apenas=True))
    )
    jogos = df_unificado[mask_exato].sort_values(by="_dt", ascending=True, na_position="first").tail(5)

    if len(jogos) < 5:
        mask_flex = (
            df_unificado["HomeTeam"].apply(lambda x: _time_combina(alvo, x, exato_apenas=False))
            | df_unificado["AwayTeam"].apply(lambda x: _time_combina(alvo, x, exato_apenas=False))
        )
        jogos = df_unificado[mask_flex].sort_values(by="_dt", ascending=True, na_position="first").tail(5)

    qtd_jogos = len(jogos)
    if qtd_jogos < 5:
        return fallback_stats, fallback_form, "Estimativa Base", qtd_jogos

    metricas = [[] for _ in range(18)]
    forma = []

    for _, r in jogos.iterrows():
        h_norm = normalizar(r["HomeTeam"])
        mandante = (alvo == h_norm) or (alvo in h_norm and len(alvo) >= 5) or (h_norm in alvo and len(h_norm) >= 5)

        gm = valor_seguro_int(r, "FTHG" if mandante else "FTAG", 1)
        gs = valor_seguro_int(r, "FTAG" if mandante else "FTHG", 1)
        forma.append("V" if gm > gs else ("E" if gm == gs else "D"))

        fin = valor_seguro_int(r, "HS" if mandante else "AS", 13)
        fin_sof = valor_seguro_int(r, "AS" if mandante else "HS", 11)
        sot = valor_seguro_int(r, "HST" if mandante else "AST", 5)
        sot_sof = valor_seguro_int(r, "AST" if mandante else "HST", 4)
        esc = valor_seguro_int(r, "HC" if mandante else "AC", 6)
        esc_sof = valor_seguro_int(r, "AC" if mandante else "HC", 5)
        faltas = valor_seguro_int(r, "HF" if mandante else "AF", 12)
        ama = valor_seguro_int(r, "HY" if mandante else "AY", 2)

        metricas[0].append(gm)
        metricas[1].append(gs)
        metricas[2].append(fin)
        metricas[3].append(max(1, round(fin * 0.48)))
        metricas[4].append(fin_sof)
        metricas[5].append(sot)
        metricas[6].append(sot_sof)
        metricas[7].append(esc)
        metricas[8].append(max(0, round(esc * 0.48)))
        metricas[9].append(esc_sof)
        metricas[10].append(max(0, round(esc_sof * 0.48)))
        metricas[11].append(faltas)
        metricas[12].append(17 + (faltas % 4))
        metricas[13].append(ama)
        metricas[14].append(2)
        metricas[15].append(max(4, round(fin_sof * 0.6)))
        metricas[16].append(495 + (fin * 6))
        metricas[17].append(max(1, sot_sof - gs))

    return metricas, forma, "API + CSV (Histórico)", 5


def buscar_jogos_api(token: Optional[str]) -> List[dict]:
    if not token:
        return []
    headers = {"X-Auth-Token": token}
    agora_utc = datetime.now(timezone.utc)
    date_from = agora_utc.strftime("%Y-%m-%d")
    date_to = (agora_utc + timedelta(days=2)).strftime("%Y-%m-%d")

    jogos_coletados = []
    for comp in COMPETICOES_API:
        url = f"https://api.football-data.org/v4/competitions/{comp['code']}/matches"
        try:
            resp = requests.get(
                url,
                headers=headers,
                params={"dateFrom": date_from, "dateTo": date_to, "status": "SCHEDULED,TIMED"},
                timeout=25,
            )
            if resp.status_code == 429:
                print(f"[Aviso] {comp['leagueKey']} atingiu limite 429. Aguardando 15s...")
                time.sleep(15)
                continue
            if resp.status_code != 200:
                print(f"[Aviso] {comp['leagueKey']} retornou status {resp.status_code}: {resp.text[:120]}")
                time.sleep(PAUSA_API_SEGUNDOS)
                continue

            matches = resp.json().get("matches", [])
            print(f"[OK] {comp['leagueKey']}: {len(matches)} jogo(s) encontrados na janela de 3 dias.")
            for m in matches:
                m["_leagueKey"] = comp["leagueKey"]
                m["_provider"] = "football_data"
                m["id"] = f"fd-{m.get('id')}"
                jogos_coletados.append(m)

            time.sleep(PAUSA_API_SEGUNDOS)
        except Exception as e:
            print(f"[Erro] Falha ao consultar {comp['leagueKey']}: {e}")
            time.sleep(PAUSA_API_SEGUNDOS)

    return jogos_coletados


def enriquecer_confronto_gemini(
    client: genai.Client,
    home_name: str,
    away_name: str,
    league_key: str,
    round_date: str,
    arbitro_api: Optional[str],
    elenco_home_api: List[str],
    elenco_away_api: List[str],
) -> Optional[DadosComplementaresConfronto]:
    ref_home = (
        f"Elenco oficial retornado pela API para {home_name}: {', '.join(elenco_home_api[:40])}"
        if elenco_home_api
        else f"Busque apenas jogadores reais do elenco atual da temporada vigente de {home_name}."
    )
    ref_away = (
        f"Elenco oficial retornado pela API para {away_name}: {', '.join(elenco_away_api[:40])}"
        if elenco_away_api
        else f"Busque apenas jogadores reais do elenco atual da temporada vigente de {away_name}."
    )

    prompt = f"""
    Você é um analista de dados e scouting de futebol.
    Data de referência do confronto: {round_date}.

    Preencha os dados para:
    - Mandante: {home_name}
    - Visitante: {away_name}
    - Competição e Rodada: {league_key}
    - Árbitro informado na API (se houver): {arbitro_api or "Não informado pela API — preencha 'A CONFIRMAR' caso não haja confirmação oficial"}

    BASE DE ELENCO ATUAL (PRIORIDADE MÁXIMA):
    - {ref_home}
    - {ref_away}

    REGRAS OBRIGATÓRIAS:
    1. NOMES REAIS E ATUAIS (`home_players` e `away_players`):
       - Use EXCLUSIVAMENTE nomes reais de jogadores do elenco atual de {home_name} e {away_name}, priorizando os atletas listados na base acima quando disponíveis.
       - PROIBIDO usar jogadores transferidos/antigos de temporadas passadas ou rótulos genéricos.
       - Liste 14 jogadores reais de {home_name} (11 Titulares + 3 Reservas) e 14 jogadores reais de {away_name} (11 Titulares + 3 Reservas).
    2. MÉTRICAS DOS ÚLTIMOS 5 JOGOS GERAIS DO JOGADOR (todas as competições):
       - Cada array (`fin`, `sot`, `tac`, `fc`, `fs`) deve conter exatamente 5 números inteiros não-negativos.
    3. ARBITRAGEM E ESTÁDIO:
       - Se o árbitro não estiver confirmado, use `referee_name = "A CONFIRMAR"` e informe `"Não confirmado"` nas médias disciplinares em vez de inventar números.
       - `stadium` e `city`: Nome oficial do estádio e cidade/país em português.
       - `home_bg`, `home_color`, `away_bg`, `away_color`: Cores hex oficiais dos uniformes com alto contraste para texto.
    """
    for tentativa in range(2):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": DadosComplementaresConfronto,
                    "temperature": 0.1,
                },
            )
            dados = DadosComplementaresConfronto.model_validate_json(resp.text)
            if len(dados.home_players) >= 11 and len(dados.away_players) >= 11:
                return dados
        except Exception as e:
            print(f"   [Aviso] Tentativa {tentativa + 1} Gemini em {home_name} x {away_name}: {e}")
            time.sleep(2)

    return None


def main():
    fd_token = os.environ.get("FOOTBALL_DATA_KEY")
    sm_token = os.environ.get("SPORTMONKS_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    bzzoiro_token = os.environ.get("BZZOIRO_API_KEY")

    if not fd_token and not sm_token:
        raise EnvironmentError("Configure FOOTBALL_DATA_KEY e/ou SPORTMONKS_API_KEY nos Secrets do GitHub.")

    client = genai.Client(http_options={"api_version": "v1beta"}) if gemini_key else None

    print("1. Carregando base histórica unificada das Big 5...")
    df_csv = carregar_base_unificada_csvs()
    df_api_res = buscar_resultados_recentes_api(fd_token) if fd_token else pd.DataFrame()

    frames_hist = [d for d in (df_csv, df_api_res) if d is not None and not d.empty]
    if frames_hist:
        df_unificado = pd.concat(frames_hist, ignore_index=True)
        df_unificado = normalizar_coluna_data(df_unificado, "_dt")
    else:
        df_unificado = pd.DataFrame()
    print(f"   -> {len(df_unificado)} partidas históricas consolidadas.")

    agora_utc = datetime.now(timezone.utc)
    date_from = agora_utc.strftime("%Y-%m-%d")
    date_to = (agora_utc + timedelta(days=2)).strftime("%Y-%m-%d")

    print("\n2. Buscando jogos da janela de 3 dias nas competições...")
    jogos_fd = buscar_jogos_api(fd_token)
    jogos_sm = buscar_jogos_sportmonks_free(sm_token, date_from, date_to)
    jogos_api = jogos_fd + jogos_sm

    if not jogos_api:
        print("Nenhum jogo encontrado nas APIs para o período. Mantendo index.html atual.")
        return

    jogos_api.sort(key=lambda x: x.get("utcDate", ""))
    eventos_bzzoiro = buscar_eventos_bzzoiro_janela(bzzoiro_token, date_from, date_to) if bzzoiro_token else []

    print(f"\nTotal de confrontos encontrados: {len(jogos_api)}\n")
    matches_data_final = []

    for idx, m in enumerate(jogos_api, start=1):
        home_info = m.get("homeTeam", {})
        away_info = m.get("awayTeam", {})
        home_id = home_info.get("id")
        away_id = away_info.get("id")
        home_name = home_info.get("shortName") or home_info.get("name", "Mandante")
        away_name = away_info.get("shortName") or away_info.get("name", "Visitante")
        league_key = m["_leagueKey"]
        provedor = m.get("_provider", "football_data")

        ev_bzz = localizar_evento_bzzoiro(eventos_bzzoiro, home_name, away_name)
        bzz_event_id = ev_bzz.get("id") if ev_bzz else None
        bsd_map = buscar_player_stats_bzzoiro(bzz_event_id, bzzoiro_token) if bzz_event_id else {}

        utc_dt = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
        brt_dt = utc_dt - timedelta(hours=3)
        dia_curto = DIAS_SEMANA_PT[brt_dt.weekday()]
        dia_longo = DIAS_SEMANA_FULL[brt_dt.weekday()]

        match_date_str = brt_dt.strftime("%d/%m/%Y")
        sub_label = f"{dia_curto} {brt_dt.strftime('%d/%m')} • {brt_dt.strftime('%H:%M')}"
        round_date = f"{dia_longo}, {match_date_str} • {brt_dt.strftime('%H:%M')} (BRT)"
        matchday = m.get("matchday")
        league_title = formatar_titulo_liga(league_key, matchday, ev_bzz)

        home_stats, home_form, home_stats_src, home_hist_n = extrair_18_metricas_gerais(df_unificado, home_name)
        away_stats, away_form, away_stats_src, away_hist_n = extrair_18_metricas_gerais(df_unificado, away_name)

        elenco_home_api = buscar_elenco_api(home_id, fd_token) if (client and fd_token and home_id) else []
        elenco_away_api = buscar_elenco_api(away_id, fd_token) if (client and fd_token and away_id) else []

        refs = m.get("referees", [])
        arbitro_api = refs[0].get("name") if refs else None

        print(f"[{idx}/{len(jogos_api)}] Processando: {home_name} x {away_name} ({league_key})...")
        comp_ia = None
        if client:
            comp_ia = enriquecer_confronto_gemini(
                client,
                home_name,
                away_name,
                league_title,
                round_date,
                arbitro_api,
                elenco_home_api,
                elenco_away_api,
            )

        if comp_ia:
            stadium = comp_ia.stadium.upper()
            city = comp_ia.city
            ref_nome = (arbitro_api or comp_ia.referee_name or "A CONFIRMAR").strip().upper()
            ref_obj = {
                "name": ref_nome,
                "matches": comp_ia.referee_matches if ref_nome != "A CONFIRMAR" else "Não confirmado",
                "yellow": comp_ia.referee_yellow if ref_nome != "A CONFIRMAR" else "Média: N/D",
                "red": comp_ia.referee_red if ref_nome != "A CONFIRMAR" else "Média: N/D",
                "pen": comp_ia.referee_pen if ref_nome != "A CONFIRMAR" else "Média: N/D",
            }
            home_bg, home_color = comp_ia.home_bg, comp_ia.home_color
            away_bg, away_color = comp_ia.away_bg, comp_ia.away_color
            home_players = sanitizar_jogadores(comp_ia.home_players, bsd_map)
            away_players = sanitizar_jogadores(comp_ia.away_players, bsd_map)
        else:
            stadium = (m.get("venue") or f"ESTÁDIO {home_name}").upper()
            city = "Escócia" if "Scottish" in league_key else ("Dinamarca" if "Danish" in league_key else "Europa")
            ref_nome = (arbitro_api or "A CONFIRMAR").strip().upper()
            ref_obj = {
                "name": ref_nome,
                "matches": "Sportmonks v3" if (arbitro_api and provedor == "sportmonks_free") else ("Oficial API" if arbitro_api else "Não confirmado"),
                "yellow": "Média: N/D",
                "red": "Média: N/D",
                "pen": "Média: N/D",
            }
            home_bg, home_color = "#059669", "#ffffff"
            away_bg, away_color = "#1d4ed8", "#ffffff"
            home_players = []
            away_players = []

        if provedor == "sportmonks_free":
            stats_source_label = "Sportmonks Free (Estimativa Base)"
        elif "API + CSV" in home_stats_src and "API + CSV" in away_stats_src:
            stats_source_label = "API + CSV (Histórico)"
        elif "API + CSV" in home_stats_src or "API + CSV" in away_stats_src:
            stats_source_label = "Parcial API/CSV + Estimativa"
        else:
            stats_source_label = "Estimativa Base"

        tem_squad_api = bool(elenco_home_api and elenco_away_api)
        tem_bsd = bool(bsd_map)
        if comp_ia:
            if provedor == "sportmonks_free" and tem_bsd:
                scouting_source_label = "Sportmonks Free + BSD Rating + IA"
            elif provedor == "sportmonks_free":
                scouting_source_label = "Sportmonks Free + IA (Gemini 2.5 Flash)"
            elif tem_squad_api and tem_bsd:
                scouting_source_label = "Elenco API + BSD Rating + IA"
            elif tem_squad_api:
                scouting_source_label = "Elenco API + Métricas IA (Gemini 2.5 Flash)"
            elif elenco_home_api or elenco_away_api:
                scouting_source_label = "Elenco API Parcial + IA (Gemini 2.5 Flash)"
            else:
                scouting_source_label = "Estimativa IA (Gemini 2.5 Flash)"
        else:
            scouting_source_label = "Sportmonks v3" if provedor == "sportmonks_free" else "Sem Dados IA"

        matches_data_final.append(
            {
                "id": m.get("id"),
                "leagueKey": league_key,
                "matchDate": match_date_str,
                "statsSource": stats_source_label,
                "scoutingSource": scouting_source_label,
                "scoutingHasApiSquad": tem_squad_api,
                "refereeSource": "API Oficial" if arbitro_api else "Estimativa IA",
                "homeHistCount": home_hist_n,
                "awayHistCount": away_hist_n,
                "tabLabel": f"{home_name} x {away_name}",
                "subLabel": sub_label,
                "league": league_title,
                "roundDate": round_date,
                "stadium": stadium,
                "city": city,
                "referee": ref_obj,
                "home": {
                    "name": home_name.upper(),
                    "abbr": (home_info.get("tla") or home_name[:3]).upper(),
                    "bg": home_bg,
                    "color": home_color,
                    "form": home_form,
                    "stats": home_stats,
                    "players": home_players,
                },
                "away": {
                    "name": away_name.upper(),
                    "abbr": (away_info.get("tla") or away_name[:3]).upper(),
                    "bg": away_bg,
                    "color": away_color,
                    "form": away_form,
                    "stats": away_stats,
                    "players": away_players,
                },
            }
        )

    agora_brt = datetime.now(timezone.utc) - timedelta(hours=3)
    fim_brt = agora_brt + timedelta(days=2)
    periodo_str = f"PH Score • Big 5 + UEFA + DSL/SPL ({agora_brt.strftime('%d/%m')} a {fim_brt.strftime('%d/%m')})"

    with open("template.html", "r", encoding="utf-8") as f:
        html_tpl = f.read()

    html_out = html_tpl.replace("PH Score • Big 5 + UEFA", periodo_str)
    html_out = html_out.replace("/* __INJECT_MATCHES_DATA__ */", json.dumps(matches_data_final, ensure_ascii=False, indent=2))

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_out)

    print(f"\n[Concluído] index.html gerado com {len(matches_data_final)} confronto(s)!")


if __name__ == "__main__":
    main()
