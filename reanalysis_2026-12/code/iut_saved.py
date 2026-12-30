# IUT vs Cauchy on saved Locat results (no rerun)
import numpy as np, pandas as pd
from scipy.stats import false_discovery_control

R = "Locat-paper/"
sets = {
    "dermis": pd.read_pickle(R + "notebooks/figures/Fig2_Dermal_Condensate/support_files/locat_df_DC14_5_2_locat01_repro.pkl"),
}
k = pd.read_pickle(R + "data/stimctrllocat2.pkl")
sets["kang_ctrl"], sets["kang_stim"] = k["ctrl"], k["stim"]

def pen(p, hs, hn):
    # same penalty formula as locat.py
    return 1 - (1 - p) * (1 - 0.05 * hs) * (1 - 0.12 * hn)

def cauchy(pc, pd_):
    a = np.clip(np.c_[pc, pd_], 1e-15, 1 - 1e-15)
    t = np.tan((0.5 - a) * np.pi).mean(1)
    return 0.5 - np.arctan(t) / np.pi

rows, calls = [], {}
for name, d in sets.items():
    d = d.copy()
    pc = d.concentration_pval.astype(float).values
    pdp = d.depletion_pval.astype(float).values
    hs, hn = d.h_size.astype(float).values, d.h_sens.astype(float).values
    cur = d.pval.astype(float).values
    cau = cauchy(pc, pdp)
    iut = np.maximum(pc, pdp)
    iut_pen = pen(iut, hs, hn)
    q_iut = false_discovery_control(iut)
    a = 0.05
    c_cur, c_iut, c_iutp = cur < a, iut < a, iut_pen < a
    rows.append(dict(
        dataset=name, genes=len(d),
        conc_sig=(pc < a).sum(), depl_sig=(pdp < a).sum(), depl_eq_1=(pdp >= 0.999).sum(),
        cauchy_raw=(cau < a).sum(),
        current_final=c_cur.sum(),
        current_with_pdep_ge_05=(c_cur & (pdp >= a)).sum(),
        current_with_pconc_ge_05=(c_cur & (pc >= a)).sum(),
        iut=c_iut.sum(), iut_plus_pen=c_iutp.sum(),
        iut_bh_q05=(q_iut < a).sum(),
        overlap_cur_iut=(c_cur & c_iut).sum(),
        cur_only=(c_cur & ~c_iut).sum(), iut_only=(~c_cur & c_iut).sum(),
        min_final_p=cur.min(), min_pdep=pdp.min(),
    ))
    d["p_iut"], d["q_iut"], d["p_cauchy_raw"] = iut, q_iut, cau
    calls[name] = d
    # genes that change status
    ch = d.loc[c_cur != c_iut, ["gene_name", "concentration_pval", "depletion_pval", "h_sens", "pval", "p_iut"]]
    ch.assign(change=np.where(c_cur[c_cur != c_iut], "lost_under_iut", "gained_under_iut")).to_csv(f"out/iut_changes_{name}.csv", index=False)
    d.drop(columns=[c for c in ["depletion_scan", "depl_scan"] if c in d]).to_csv(f"out/iut_all_{name}.csv", index=False)

res = pd.DataFrame(rows).set_index("dataset").T
print(res.to_string())
res.to_csv("out/iut_summary_saved.csv")
