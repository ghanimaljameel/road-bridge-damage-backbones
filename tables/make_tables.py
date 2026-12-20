"""Tables 2-4 and Supplementary Tables S1-S4, built from the results ledger.

Table 1 (the two protocols side by side) is text, written from the paper and code
of Li et al. (2026); it is kept as tables/table1_protocol.csv."""
import os
import json, pandas as pd, numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L=json.load(open(f"{R}/analysis/results_ledger.json"))
v=lambda k: L[k]["value"]
ORDER=["EfficientNet-B1 (baseline)","MobileNetV3-L (baseline)","ResNet-152 (baseline)","ConvNeXt V2-T","EfficientNetV2-S","Swin-T","DINOv2 ViT-S/14","MobileNetV4-M"]
SH={m:m.replace(" (baseline)","") for m in ORDER}; K={m:SH[m].lower().replace(" ","").replace("-","").replace("/","") for m in ORDER}
LAB={m:SH[m]+("*" if "baseline" in m else "") for m in ORDER}
TIMM={"EfficientNet-B1 (baseline)":"efficientnet_b1.ft_in1k","MobileNetV3-L (baseline)":"mobilenetv3_large_100.ra_in1k",
 "ResNet-152 (baseline)":"resnet152.tv2_in1k","ConvNeXt V2-T":"convnextv2_tiny.fcmae_ft_in22k_in1k","EfficientNetV2-S":"tf_efficientnetv2_s.in21k_ft_in1k",
 "Swin-T":"swin_tiny_patch4_window7_224.ms_in22k_ft_in1k","DINOv2 ViT-S/14":"vit_small_patch14_dinov2.lvd142m","MobileNetV4-M":"mobilenetv4_conv_medium.e500_r256_in1k"}
FAM={"EfficientNet-B1 (baseline)":"CNN","MobileNetV3-L (baseline)":"CNN (mobile)","ResNet-152 (baseline)":"CNN","ConvNeXt V2-T":"CNN",
 "EfficientNetV2-S":"CNN","Swin-T":"Transformer","DINOv2 ViT-S/14":"Transformer (self-supervised)","MobileNetV4-M":"CNN (mobile)"}
PRE={"EfficientNet-B1 (baseline)":"ImageNet-1k","MobileNetV3-L (baseline)":"ImageNet-1k","ResNet-152 (baseline)":"ImageNet-1k",
 "ConvNeXt V2-T":"FCMAE, ImageNet-22k → 1k","EfficientNetV2-S":"ImageNet-21k → 1k","Swin-T":"ImageNet-22k → 1k","DINOv2 ViT-S/14":"LVD-142M (self-supervised)","MobileNetV4-M":"ImageNet-1k"}
LR={"EfficientNet-B1 (baseline)":"3 × 10⁻⁴","MobileNetV3-L (baseline)":"3 × 10⁻⁴","ResNet-152 (baseline)":"3 × 10⁻⁴","ConvNeXt V2-T":"1 × 10⁻⁴",
 "EfficientNetV2-S":"2 × 10⁻⁴","Swin-T":"1 × 10⁻⁴","DINOv2 ViT-S/14":"5 × 10⁻⁵","MobileNetV4-M":"3 × 10⁻⁴"}
# Table 2 models + cost
t2=pd.DataFrame([{"Model":LAB[m],"Family":FAM[m],"Pretraining":PRE[m],"timm weights":TIMM[m],"Peak LR":LR[m],
  "Params (M)":f'{v("params_m_"+K[m]):.2f}',"GMACs":f'{v("gmacs_"+K[m]):.2f}',"CPU latency (ms)":f'{v("cpu_ms_"+K[m]):.1f}'} for m in ORDER])
t2[["Model","timm weights"]].rename(columns={"timm weights":"timm checkpoint"}).to_csv(f"{R}/tables/tableS3_checkpoints.csv",index=False)
t2.drop(columns=["timm weights"]).to_csv(f"{R}/tables/table2_models.csv",index=False)
# Table 3 main results, sorted by mean rank
order_rank=sorted(ORDER,key=lambda m:v("mean_rank_"+K[m]))
rows=[]
for m in order_rank:
    r={"Model":LAB[m]}
    for c,n in [("accuracy","Accuracy"),("precision","Precision"),("recall","Recall"),("f1","F1"),("auc","ROC AUC"),("mcc","MCC")]:
        r[n]=f'{v(f"{c}_mean_{K[m]}"):.2f} ± {v(f"{c}_sd_{K[m]}"):.2f}'
    r["Mean rank"]=f'{v("mean_rank_"+K[m]):.2f}'
    r["Li et al. accuracy / F1"]=(f'{v("li2026_accuracy_"+K[m]):.2f} / {v("li2026_f1_"+K[m]):.2f}' if f"li2026_accuracy_{K[m]}" in L else "–")
    rows.append(r)
_t3=pd.DataFrame(rows); _t3.drop(columns=["Precision","Recall"]).to_csv(f"{R}/tables/table3_results.csv",index=False)
# Supplementary S4: precision and recall, with the single-split values of Li et al.
s4=_t3[["Model","Precision","Recall"]].copy()
s4["Li et al. precision / recall"]=[(f'{v("li2026_precision_"+K[m]):.2f} / {v("li2026_recall_"+K[m]):.2f}' if f"li2026_precision_{K[m]}" in L else "–") for m in order_rank]
s4.to_csv(f"{R}/tables/tableS4_precision_recall.csv",index=False)
# Table 4 tests vs EfficientNet-B1
rows=[]
for m in order_rank:
    if m=="EfficientNet-B1 (baseline)": continue
    k=K[m]; nk=f"nemenyi_p_efficientnetb1_vs_{k}"
    rows.append({"Model":LAB[m],"ΔF1 (pp)":f'{v("ct_diff_f1_"+k):.2f}',"Corrected 95% CI":f'{v("ct_ci_lo_"+k):.2f} to {v("ct_ci_hi_"+k):.2f}',
     "t (df = 14)":f'{v("ct_t_"+k):.2f}',"p":f'{v("ct_p_"+k):.3f}',"Holm p":f'{v("ct_pholm_"+k):.2f}',
     "Nemenyi p":(f'{v(nk):.4f}' if v(nk)>=0.0001 else "<0.0001")})
pd.DataFrame(rows).to_csv(f"{R}/tables/table4_tests_vs_b1.csv",index=False)
# Supplementary S1: per-seed mean accuracy and run range
rows=[{"Model":LAB[m],"Seed 0":f'{v("acc_mean_seed0_"+K[m]):.2f}',"Seed 1":f'{v("acc_mean_seed1_"+K[m]):.2f}',"Seed 2":f'{v("acc_mean_seed2_"+K[m]):.2f}',
  "Lowest run":f'{v("accuracy_min_"+K[m]):.2f}',"Highest run":f'{v("accuracy_max_"+K[m]):.2f}',"Runs at 100%":v("n_perfect_runs_"+K[m]),
  "Best epoch, median (range)":f'{v("epochs_median_"+K[m]):g} ({v("epochs_min_"+K[m])}–{v("epochs_max_"+K[m])})'} for m in order_rank]
pd.DataFrame(rows).to_csv(f"{R}/tables/tableS1_per_seed.csv",index=False)
# S2 bootstrap seed 0
rows=[{"Model":LAB[m],"Accuracy 95% CI":v("boot_seed0_accuracy_ci_"+K[m]),"F1 95% CI":v("boot_seed0_f1_ci_"+K[m]),"Recall 95% CI":v("boot_seed0_recall_ci_"+K[m])} for m in order_rank]
pd.DataFrame(rows).to_csv(f"{R}/tables/tableS2_bootstrap_seed0.csv",index=False)
for f in ["table2_models","table3_results","table4_tests_vs_b1","tableS1_per_seed","tableS2_bootstrap_seed0"]:
    print(f); print(pd.read_csv(f"{R}/tables/{f}.csv").to_string(index=False)); print()
