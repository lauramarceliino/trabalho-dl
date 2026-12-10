
"""
Constrói global/local views de TCEs do Kepler DR24.

Google Colab:
    !pip install lightkurve pandas numpy

Teste:
    python 01_build_dataset.py --n_tces 100 --out data_test_dr24 --workers 2

Execução maior:
    python 01_build_dataset.py --n_tces 1000 --out data_dr24 --workers 4

Saída:
    <out>/dataset.npz

    g        : (N, 2001) visão global
    l        : (N, 201)  visão local
    y        : (N,)      1=PC, 0=AFP/NTP
    kepid    : (N,)      identificador da estrela
    period   : (N,)      período orbital
    duration : (N,)      duração do trânsito em dias
"""

import argparse
import glob
import os
import warnings

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# CONSULTA AO NASA EXOPLANET ARCHIVE
# Utiliza DR24 para obter os rótulos históricos do Autovetter.
# ============================================================

TAP = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+kepid,tce_plnt_num,tce_period,"
    "tce_time0bk,tce_duration,av_training_set"
    "+from+q1_q17_dr24_tce"
    "+where+av_training_set+in+('PC','AFP','NTP')"
    "&format=csv"
)

G_BINS = 2001
L_BINS = 201


# ============================================================
# BINNING: CONVERSÃO DA CURVA DE LUZ EM VETORES
# ============================================================

def binned_median(x, y, lo, hi, nbins):

    edges = np.linspace(lo, hi, nbins + 1)

    idx = np.digitize(x, edges) - 1

    out = np.full(nbins, np.nan)

    for i in range(nbins):

        v = y[idx == i]

        if v.size:
            out[i] = np.median(v)

    ok = ~np.isnan(out)

    # Descarta curvas com menos de 50% dos bins preenchidos
    if ok.sum() < nbins * 0.5:
        return None

    # Interpola os bins vazios
    out[~ok] = np.interp(
        np.flatnonzero(~ok),
        np.flatnonzero(ok),
        out[ok]
    )

    return out


# ============================================================
# NORMALIZAÇÃO
# ============================================================

def normalize(v):

    v = v - np.median(v)

    return v / max(abs(v.min()), 1e-8)


# ============================================================
# PROCESSAMENTO DE UMA ESTRELA
# ============================================================

def process_star(kepid, tces, out_dir):

    import lightkurve as lk

    path = os.path.join(out_dir, f"kic_{kepid}.npz")

    # Reutiliza arquivo já processado
    if os.path.exists(path):
        return kepid, "cache"

    try:

        # Busca as curvas de luz do Kepler
        coll = lk.search_lightcurve(
            f"KIC {kepid}",
            author="Kepler",
            cadence="long"
        ).download_all()

        if coll is None or len(coll) == 0:
            return kepid, "sem curvas de luz disponíveis"

        lc = (
            coll.stitch()
            .remove_nans()
            .remove_outliers(
                sigma_upper=5,
                sigma_lower=50
            )
        )

        if len(lc.time) == 0:
            return kepid, "curva de luz vazia"

    except Exception as e:

        return kepid, f"erro no download: {str(e)[:180]}"

    G, L, Y, P, D = [], [], [], [], []

    erros = 0

    # Processa todos os TCEs associados à estrela
    for _, r in tces.iterrows():

        try:

            per = float(r.tce_period)

            t0 = float(r.tce_time0bk)

            # Converte duração de horas para dias
            dur = float(r.tce_duration) / 24.0

            if per <= 0 or dur <= 0:
                erros += 1
                continue

            # Máscara dos trânsitos para o flatten
            mask = lc.create_transit_mask(
                period=per,
                transit_time=t0,
                duration=dur * 3
            )

            # Janela ímpar para remoção da tendência
            win = max(
                101,
                int(3 * dur / 0.0204) | 1
            )

            flat = lc.flatten(
                window_length=win,
                mask=mask
            )

            # Dobra a curva de luz pelo período orbital
            f = flat.fold(
                period=per,
                epoch_time=t0
            )

            ph = f.time.value
            fl = f.flux.value

            # Visão global
            g = binned_median(
                ph,
                fl,
                -per / 2,
                per / 2,
                G_BINS
            )

            # Visão local: região próxima ao trânsito
            l = binned_median(
                ph,
                fl,
                -2 * dur,
                2 * dur,
                L_BINS
            )

            if g is None or l is None:
                erros += 1
                continue

            # Normalização das duas representações
            G.append(normalize(g))
            L.append(normalize(l))

            # 1 = Planet Candidate
            # 0 = Astrophysical False Positive ou
            #     Non-Transiting Phenomenon
            Y.append(
                int(r.av_training_set == "PC")
            )

            P.append(per)
            D.append(dur)

        except Exception:
            erros += 1
            continue

    # Salva somente se houver TCEs processados
    if G:

        np.savez(
            path,

            g=np.array(G, dtype=np.float32),

            l=np.array(L, dtype=np.float32),

            y=np.array(Y, dtype=np.int64),

            kepid=np.full(
                len(G),
                int(kepid),
                dtype=np.int64
            ),

            period=np.array(P, dtype=np.float32),

            duration=np.array(D, dtype=np.float32)
        )

        return kepid, f"ok ({len(G)}/{len(tces)}), ignorados: {erros}"

    return kepid, f"nenhum TCE válido ({len(tces)} analisados, {erros} ignorados)"


# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Constrói dataset de TCEs do Kepler DR24."
    )

    ap.add_argument(
        "--n_tces",
        type=int,
        default=4000
    )

    ap.add_argument(
        "--out",
        default="data"
    )

    ap.add_argument(
        "--workers",
        type=int,
        default=4
    )

    a = ap.parse_args()

    if a.n_tces <= 0:
        ap.error("--n_tces precisa ser maior que zero.")

    if a.workers <= 0:
        ap.error("--workers precisa ser maior que zero.")

    os.makedirs(a.out, exist_ok=True)

    print("=" * 60)
    print("CONSTRUÇÃO DO DATASET - KEPLER DR24")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Download dos TCEs rotulados
    # --------------------------------------------------------

    print("\nConsultando NASA Exoplanet Archive...")

    try:

        df = pd.read_csv(TAP)

    except Exception as e:

        raise RuntimeError(
            f"Falha ao consultar o NASA Exoplanet Archive: {e}"
        )

    required = [
        "kepid",
        "tce_period",
        "tce_time0bk",
        "tce_duration",
        "av_training_set"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise RuntimeError(
            f"Colunas ausentes na consulta TAP: {missing}"
        )

    # --------------------------------------------------------
    # 2. Limpeza dos registros
    # --------------------------------------------------------

    df = df.dropna(
        subset=required
    ).copy()

    df = df[
        df["av_training_set"].isin(
            ["PC", "AFP", "NTP"]
        )
    ].copy()

    print("\nDistribuição dos TCEs:")

    print("Total:", len(df))

    print(
        "PC:",
        (df.av_training_set == "PC").sum()
    )

    print(
        "AFP:",
        (df.av_training_set == "AFP").sum()
    )

    print(
        "NTP:",
        (df.av_training_set == "NTP").sum()
    )

    if df.empty:

        raise RuntimeError(
            "Nenhum TCE rotulado encontrado. "
            "Verifique a tabela DR24 e a consulta TAP."
        )

    # --------------------------------------------------------
    # 3. Seleção de estrelas
    # Amostragem por KIC, não por TCE.
    # --------------------------------------------------------

    rng = np.random.default_rng(42)

    stars = rng.permutation(
        df.kepid.unique()
    )

    sel = []
    n = 0

    for s in stars:

        sel.append(s)

        n += (df.kepid == s).sum()

        if n >= a.n_tces:
            break

    df = df[
        df.kepid.isin(sel)
    ].copy()

    groups = {
        k: g
        for k, g in df.groupby("kepid")
    }

    print("\nSeleção da amostra:")

    print("TCEs selecionados:", len(df))

    print("Estrelas selecionadas:", len(groups))

    # --------------------------------------------------------
    # 4. Processamento das curvas de luz
    # --------------------------------------------------------

    print("\nIniciando processamento...\n")

    with ProcessPoolExecutor(
        max_workers=a.workers
    ) as ex:

        futs = [
            ex.submit(
                process_star,
                k,
                g,
                a.out
            )
            for k, g in groups.items()
        ]

        for i, f in enumerate(
            as_completed(futs),
            1
        ):

            try:

                k, msg = f.result()

                print(
                    f"[{i}/{len(futs)}] KIC {k}: {msg}",
                    flush=True
                )

            except Exception as e:

                print(
                    f"[{i}/{len(futs)}] ERRO: {e}",
                    flush=True
                )

    # --------------------------------------------------------
    # 5. Verificação dos arquivos processados
    # --------------------------------------------------------

    files = glob.glob(
        os.path.join(a.out, "kic_*.npz")
    )

    if not files:

        raise RuntimeError(
            "\nNenhum arquivo de estrela foi gerado.\n"
            "Verifique os downloads das curvas de luz, "
            "a conexão com o MAST e os erros de processamento."
        )

    print("\nArquivos individuais encontrados:", len(files))

    # --------------------------------------------------------
    # 6. Concatenação dos resultados
    # --------------------------------------------------------

    keys = [
        "g",
        "l",
        "y",
        "kepid",
        "period",
        "duration"
    ]

    arrays = {
        key: []
        for key in keys
    }

    for file in files:

        with np.load(file) as data:

            for key in keys:
                arrays[key].append(data[key])

    # Verifica se existem arrays para concatenar
    if not arrays["g"]:

        raise RuntimeError(
            "Nenhum dado válido foi encontrado para concatenar."
        )

    dataset = {
        key: np.concatenate(
            arrays[key],
            axis=0
        )
        for key in keys
    }

    # --------------------------------------------------------
    # 7. Salva o dataset final
    # --------------------------------------------------------

    output_file = os.path.join(
        a.out,
        "dataset.npz"
    )

    np.savez_compressed(
        output_file,
        **dataset
    )

    # --------------------------------------------------------
    # 8. Resumo final
    # --------------------------------------------------------

    y = dataset["y"]

    total = len(y)

    pcs = int(np.sum(y == 1))

    non_pc = int(np.sum(y == 0))

    print("\n" + "=" * 60)

    print("DATASET CONSTRUÍDO COM SUCESSO!")

    print("=" * 60)

    print("Total de TCEs processados:", total)

    print("Planet Candidates (PC):", pcs)

    print("AFP/NTP:", non_pc)

    print("Proporção de PC:", f"{y.mean():.2%}")

    print("\nDimensões dos dados:")

    for key in keys:
        print(f"{key}: {dataset[key].shape}")

    print("\nArquivo salvo em:")

    print(output_file)

    print("=" * 60)


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    main()

