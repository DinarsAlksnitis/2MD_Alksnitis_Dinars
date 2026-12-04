import math
from statistics import NormalDist

import numpy as np
import pandas as pd

def pieprasijuma_likne(cenas, daudzumi):
    """
    Novērtē pieprasījuma līkni Q(p) = A * p^e no vairākiem novērojumiem

    Argumenti:
    cenas - Zināmās produkta cenas
    daudzumi - Pieprasījums pie katras cenas
    """

    if len(cenas) != len(daudzumi) or len(cenas) < 2:
        raise ValueError("Nepareizi ievadīti dati")

    e, ln_A = np.polyfit(np.log(cenas), np.log(daudzumi), 1)
    A = math.exp(ln_A)

    return {"elastiba": float(e), "A": A}

def simulet_pieprasijumu(cena, A, e, dienas=365, seed=None):
    """
    Ģenerē nejaušu dienas pieprasījumu pie dotās cenas

    Argumenti:
    cena - Produkta pārdošanas cena
    A - Mēroga konstante
    e - Pieprasījuma cenu elastība
    dienas - Simulējamo dienu skaits
    seed
    """

    vid_pieprasijums = A * cena ** e
    rng = np.random.default_rng(seed)
    pieprasijums = rng.poisson(vid_pieprasijums, size=dienas)

    return pieprasijums


# 
def krajumu_politika(vid_pieprasijums, std_pieprasijums, pasutijuma_izmaksas,
                     glabasanas_izmaksas, piegades_laiks, apkalposanas_limenis=0.95):
    """
    Aprēķina pasūtījuma apjomu Q un pasūtījuma punktu R
    
    Argumenti:
    vid_pieprasijums - Vidējais dienas pieprasījums
    std_pieprasijums - Pieprasījuma standartnovirze
    pasutijuma_izmaksas - Vienas pasūtīšanas izmaksas
    glabasanas_izmaksas - Vienas vienības glabāšanas izmaksas dienā
    piegades_laiks - Piegādes laiks dienās
    apkalposanas_limenis - Varbūtība, ka krājums nebeigsies
    """

    if vid_pieprasijums <= 0 or pasutijuma_izmaksas <= 0 or glabasanas_izmaksas <= 0:
        raise ValueError("Nepareizi ievadīti dati")

    z = NormalDist().inv_cdf(apkalposanas_limenis)

    Q = math.ceil(math.sqrt(2 * vid_pieprasijums * pasutijuma_izmaksas / glabasanas_izmaksas))
    drosibas_krajums = z * std_pieprasijums * math.sqrt(piegades_laiks)
    R = math.ceil(vid_pieprasijums * piegades_laiks + drosibas_krajums)

    return {"Q": Q, "R": R, "drosibas_krajums": float(drosibas_krajums)}

def simulet_krajumus(pieprasijums, Q, R, cena, pasizmaksa,
                     pasutijuma_izmaksas, glabasanas_izmaksas, piegades_laiks):
    """
    Simulē noliktavu pa dienām pēc (Q, R) politikas

    Argumenti:
    pieprasijums - Dienas pieprasījums
    Q - Pasūtījuma apjoms
    R - Pasūtījuma punkts
    cena - Produkta pārdošanas cena
    pasizmaksa - Viena produkta mainīgās izmaksas
    pasutijuma_izmaksas - Vienas pasūtīšanas izmaksas
    glabasanas_izmaksas - Glabāšanas izmaksas dienā
    piegades_laiks - Piegādes laiks dienās
    """

    dienas = len(pieprasijums)
    krajums = R + Q
    cela = 0
    piegades = np.zeros(dienas + piegades_laiks + 1, dtype=int)

    pardots = np.zeros(dienas, dtype=int)
    krajums_beigas = np.zeros(dienas, dtype=int)
    pelna = np.zeros(dienas)

    for t in range(dienas):
        # piegade
        krajums += piegades[t]
        cela -= piegades[t]

        # pardosana
        pardots[t] = min(krajums, pieprasijums[t])
        krajums -= pardots[t]

        # pasutisana
        izmaksas = glabasanas_izmaksas * krajums
        if krajums + cela <= R:
            piegades[t + piegades_laiks] += Q
            cela += Q
            izmaksas += pasutijuma_izmaksas

        krajums_beigas[t] = krajums
        pelna[t] = (cena - pasizmaksa) * pardots[t] - izmaksas

    dati = pd.DataFrame({
        "diena": np.arange(1, dienas + 1),
        "pieprasijums": pieprasijums,
        "pardots": pardots,
        "krajums": krajums_beigas,
        "pelna": pelna,
    })

    return dati

def optimala_politika(pieprasijums, Q_vertibas, R_vertibas, cena, pasizmaksa,
                      pasutijuma_izmaksas, glabasanas_izmaksas, piegades_laiks):
    """
    Atrod (Q, R) kombināciju ar lielāko kopējo peļņu

    Argumenti:
    pieprasijums - Dienas pieprasījums
    Q_vertibas - Pārbaudāmie pasūtījuma apjomi
    R_vertibas - Pārbaudāmie pasūtījuma punkti
    cena - Produkta pārdošanas cena
    pasizmaksa - Viena produkta mainīgās izmaksas
    pasutijuma_izmaksas - Vienas pasūtīšanas izmaksas
    glabasanas_izmaksas - Glabāšanas izmaksas dienā
    piegades_laiks - Piegādes laiks dienās
    """
    labakais = {"Q": None, "R": None, "pelna": -math.inf}

    for Q in Q_vertibas:
        for R in R_vertibas:
            dati = simulet_krajumus(pieprasijums, Q, R, cena, pasizmaksa,
                                    pasutijuma_izmaksas, glabasanas_izmaksas, piegades_laiks)
            pelna = float(dati["pelna"].sum())
            if pelna > labakais["pelna"]:
                labakais = {"Q": Q, "R": R, "pelna": pelna}

    return labakais
