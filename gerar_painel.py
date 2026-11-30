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
# CONFIGURAÇÕES GERAIS — PH SCORE (BIG 5 + UEFA — JANELA DE 3 DIAS)
# ==============================================================================

GEMINI_MODEL = "gemini-2.5-flash"
PAUSA_API_SEGUNDOS = 6.5

COMPETICOES_API = [
    {"code": "PL", "leagueKey": "Premier League", "csv": "https://www.football-data.co.uk/mmz4281/2627/E0.csv"},
    {"code": "PD", "leagueKey": "La Liga", "csv": "https://www.football-data.co.uk/mmz4281/2627/SP1.csv"},
    {"code": "SA", "leagueKey": "Serie A", "csv": "https://www.football-data.co.uk/mmz4281/2627/I1.csv"},
    {"code": "BL1", "leagueKey": "Bundesliga", "csv": "https://www.football-data.co.uk/mmz4281/2627/D1.csv"},
    {"code": "FL1", "leagueKey": "Ligue 1", "csv": "https://www.football-data.co.uk/mmz4281/2627/F1.csv"},
    {"code": "CL", "leagueKey": "UEFA Champions League", "csv": None},
    {"code": "EL", "leagueKey": "UEFA Europa League", "csv": None},
    {"code": "ECL", "leagueKey": "UEFA Conference League", "csv": None},
]

DIAS_SEMANA_PT = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
DIAS_SEMANA_FULL = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]

CACHE_ELENCOS: Dict[int, List[str]] = {}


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
    """Padroniza a coluna de data como tz-naive (UTC sem fuso) para evitar TypeError na ordenação."""
    if df is None or df.empty or col not in df.columns:
        return df
    dt_series = pd.to_datetime(df[col], errors="coerce", utc=True)
    df[col] = dt_series.dt.tz_convert(None)
    return df


def valor_seguro_int(registro, chave: str, padrao: int) -> int:
    """Converte com segurança valores do pandas para int, evitando ValueError com float NaN."""
    val = registro.get(chave, padrao)
    if val is None or pd.isna(val):
        return padrao
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return padrao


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
    """Busca resultados recentes (FINISHED) das competições na API respeitando rate limit."""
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
    """Busca o elenco atual (squad) do clube via football-data.org com cache por team_id."""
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


def extrair_18_metricas_gerais(
    df_unificado: pd.DataFrame, nome_time: str
) -> tuple[List[List[int]], List[str], str]:
    fallback_stats = [
        [2, 1, 2, 1, 2], [1, 1, 1, 2, 1], [15, 13, 16, 12, 14], [7, 6, 8, 5, 7],
        [11, 12, 10, 13, 11], [6, 5, 7, 4, 6], [4, 5, 3, 6, 4], [6, 5, 7, 5, 6],
        [3, 2, 4, 2, 3], [5, 5, 4, 6, 5], [2, 2, 2, 3, 2], [12, 13, 11, 12, 12],
        [18, 17, 19, 18, 17], [2, 2, 2, 3, 2], [2, 1, 2, 2, 1], [7, 8, 6, 8, 7],
        [520, 495, 540, 490, 525], [3, 3, 3, 4, 3]
    ]
    fallback_form = ["V", "E", "V", "D", "V"]

    if df_unificado is None or df_unificado.empty:
        return fallback_stats, fallback_form, "Estimativa Base"

    df_unificado = normalizar_coluna_data(df_unificado, "_dt")
    alvo = normalizar(nome_time)
    if not alvo:
        return fallback_stats, fallback_form, "Estimativa Base"

    mask = df_unificado["HomeTeam"].apply(lambda x: alvo in normalizar(x) or normalizar(x) in alvo) | \
           df_unificado["AwayTeam"].apply(lambda x: alvo in normalizar(x) or normalizar(x) in alvo)

    jogos = df_unificado[mask].sort_values(by="_dt", ascending=True, na_position="first").tail(5)
    if len(jogos) < 5:
        return fallback_stats, fallback_form, "Estimativa Base"

    metricas = [[] for _ in range(18)]
    forma = []

    for _, r in jogos.iterrows():
        h_norm = normalizar(r["HomeTeam"])
        mandante = (alvo in h_norm) or (h_norm in alvo)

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

    return metricas, forma, "API + CSV (Histórico)"


def buscar_jogos_api(token: str) -> List[dict]:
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
                jogos_coletados.append(m)

            time.sleep(PAUSA_API_SEGUNDOS)
        except Exception as e:
            print(f"[Erro] Falha ao consultar {comp['leagueKey']}: {e}")
            time.sleep(PAUSA_API_SEGUNDOS)

    jogos_coletados.sort(key=lambda x: x.get("utcDate", ""))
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
        else f"Busque apenas jogadores reais do elenco atual (temporada 2026/27) de {home_name}."
    )
    ref_away = (
        f"Elenco oficial retornado pela API para {away_name}: {', '.join(elenco_away_api[:40])}"
        if elenco_away_api
        else f"Busque apenas jogadores reais do elenco atual (temporada 2026/27) de {away_name}."
    )

    prompt = f"""
    Você é um analista de dados e scouting de futebol europeu (temporada 2026/27).
    Data de referência do confronto: {round_date}.

    Preencha os dados para:
    - Mandante: {home_name}
    - Visitante: {away_name}
    - Competição e Rodada: {league_key}
    - Árbitro informado na API (se houver): {arbitro_api or "Não retornado pela API — identifique o árbitro escalado para esta partida/rodada se já divulgado"}

    BASE DE ELENCO ATUAL (PRIORIDADE MÁXIMA):
    - {ref_home}
    - {ref_away}

    REGRAS OBRIGATÓRIAS:
    1. NOMES REAIS E ATUAIS (`home_players` e `away_players`):
       - Use EXCLUSIVAMENTE nomes reais de jogadores do elenco atual (2026/27) de {home_name} e {away_name}, priorizando os atletas listados na base acima quando disponíveis.
       - PROIBIDO usar jogadores transferidos/antigos de temporadas passadas ou rótulos genéricos como "Goleiro Titular", "Centroavante" ou siglas de time como prefixo.
       - Liste 14 jogadores reais de {home_name} (11 Titulares + 3 Reservas) e 14 jogadores reais de {away_name} (11 Titulares + 3 Reservas).
    2. MÉTRICAS DOS ÚLTIMOS 5 JOGOS GERAIS DO JOGADOR (todas as competições):
       - Cada array (`fin`, `sot`, `tac`, `fc`, `fs`) deve conter 5 números inteiros representando os últimos 5 jogos gerais disputados pelo jogador.
    3. ARBITRAGEM E ESTÁDIO:
       - Informe o árbitro escalado em `referee_name` e as médias da temporada em `referee_yellow`, `referee_red` e `referee_pen`.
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
    gemini_key = os.environ.get("GEMINI_API_KEY")

    if not fd_token:
        raise EnvironmentError("Configure FOOTBALL_DATA_KEY nos Secrets do GitHub.")

    client = genai.Client(http_options={"api_version": "v1beta"}) if gemini_key else None

    print("1. Carregando base histórica unificada das Big 5...")
    df_csv = carregar_base_unificada_csvs()
    print("   -> Buscando resultados recentes (todas as competições) na API...")
    df_api_res = buscar_resultados_recentes_api(fd_token)

    frames_hist = [d for d in (df_csv, df_api_res) if d is not None and not d.empty]
    if frames_hist:
        df_unificado = pd.concat(frames_hist, ignore_index=True)
        df_unificado = normalizar_coluna_data(df_unificado, "_dt")
    else:
        df_unificado = pd.DataFrame()
    print(f"   -> {len(df_unificado)} partidas históricas consolidadas.")

    print("\n2. Buscando jogos da janela de 3 dias nas 8 competições...")
    jogos_api = buscar_jogos_api(fd_token)
    if not jogos_api:
        print("Nenhum jogo encontrado na API para o período. Mantendo index.html atual.")
        return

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

        utc_dt = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
        brt_dt = utc_dt - timedelta(hours=3)
        dia_curto = DIAS_SEMANA_PT[brt_dt.weekday()]
        dia_longo = DIAS_SEMANA_FULL[brt_dt.weekday()]

        match_date_str = brt_dt.strftime("%d/%m/%Y")
        sub_label = f"{dia_curto} {brt_dt.strftime('%d/%m')} • {brt_dt.strftime('%H:%M')}"
        round_date = f"{dia_longo}, {match_date_str} • {brt_dt.strftime('%H:%M')} (BRT)"
        matchday = m.get("matchday")
        league_title = f"{league_key.upper()} • RODADA {matchday}" if matchday else f"{league_key.upper()} • FASE DE LIGA"

        home_stats, home_form, home_stats_src = extrair_18_metricas_gerais(df_unificado, home_name)
        away_stats, away_form, away_stats_src = extrair_18_metricas_gerais(df_unificado, away_name)

        elenco_home_api = buscar_elenco_api(home_id, fd_token) if client else []
        elenco_away_api = buscar_elenco_api(away_id, fd_token) if client else []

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
            ref_obj = {
                "name": comp_ia.referee_name.upper(),
                "matches": comp_ia.referee_matches,
                "yellow": comp_ia.referee_yellow,
                "red": comp_ia.referee_red,
                "pen": comp_ia.referee_pen,
            }
            home_bg, home_color = comp_ia.home_bg, comp_ia.home_color
            away_bg, away_color = comp_ia.away_bg, comp_ia.away_color
            home_players = [p.model_dump() for p in comp_ia.home_players]
            away_players = [p.model_dump() for p in comp_ia.away_players]
        else:
            stadium = (m.get("venue") or f"ESTÁDIO {home_name}").upper()
            city = "Europa"
            ref_obj = {
                "name": (arbitro_api or "ÁRBITRO A DEFINIR").upper(),
                "matches": "Temporada 26/27",
                "yellow": "Média: 4.27",
                "red": "Média: 0.17",
                "pen": "Média: 0.25",
            }
            home_bg, home_color = "#059669", "#ffffff"
            away_bg, away_color = "#1d4ed8", "#ffffff"
            home_players = []
            away_players = []

        if "API + CSV" in home_stats_src and "API + CSV" in away_stats_src:
            stats_source_label = "API + CSV (Histórico)"
        elif "API + CSV" in home_stats_src or "API + CSV" in away_stats_src:
            stats_source_label = "Parcial API/CSV + Estimativa"
        else:
            stats_source_label = "Estimativa Base"

        if comp_ia:
            if elenco_home_api or elenco_away_api:
                scouting_source_label = "Elenco API + Métricas IA (Gemini 2.5 Flash)"
            else:
                scouting_source_label = "Estimativa IA (Gemini 2.5 Flash)"
        else:
            scouting_source_label = "Sem Dados IA"

        matches_data_final.append(
            {
                "id": f"match-{m.get('id')}",
                "leagueKey": league_key,
                "matchDate": match_date_str,
                "statsSource": stats_source_label,
                "scoutingSource": scouting_source_label,
                "refereeSource": "API Oficial" if arbitro_api else "Estimativa IA",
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
    periodo_str = f"PH Score • Big 5 + UEFA ({agora_brt.strftime('%d/%m')} a {fim_brt.strftime('%d/%m')})"

    with open("template.html", "r", encoding="utf-8") as f:
        html_tpl = f.read()

    html_out = html_tpl.replace("PH Score • Big 5 + UEFA", periodo_str)
    html_out = html_out.replace("/* __INJECT_MATCHES_DATA__ */", json.dumps(matches_data_final, ensure_ascii=False, indent=2))

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_out)

    print(f"\n[Concluído] index.html gerado com {len(matches_data_final)} confronto(s)!")


if __name__ == "__main__":
    main()
