# CSE480 Machine Vision — Milestone 1 (Oxford-IIIT Pet)

Features (handcrafted · frozen Swin-Tiny · bag of visual words) → mRMR → from-scratch 1-NN / K-NN.
Ain Shams University, Faculty of Engineering, Fall 2026.

**افتح `dashboard/index.html` في المتصفح الأول.** فيه شرح المشروع كله بالعربي، مرحلة مرحلة، وكل الأرقام فيه من التشغيل الحقيقي.

## النتايج الأساسية (TEST، الـ K-NN المتظبط على VAL)
| Feature set | features | TEST acc | TEST macro-F1 |
|---|---|---|---|
| Colour | 90 | 5.4 % | 5.3 % |
| LBP | 295 | 6.4 % | 6.4 % |
| GLCM | 80 | 5.5 % | 5.5 % |
| HOG | 1764 | 9.3 % | 8.9 % |
| Pooled HOG | 144 | 6.0 % | 5.9 % |
| All handcrafted | 2373 | 10.3 % | 9.8 % |
| **Swin-T backbone (frozen)** | 768 | **89.5 %** | **89.3 %** |
| BoVW (V=100) | 100 | 9.5 % | 8.9 % |
| ALL | 3241 | 75.3 % | 74.9 % |
| mRMR k=100 on ALL | 100 | 89.3 % | 89.1 % |

Splits: TRAIN 2,944 · VAL 736 · TEST 3,669. Final preprocessing: 64×64 (no filter/contrast/normalisation). Full tables in `results/tables/`, report in `report/milestone1_report.pdf`.

## التشغيل على Windows (VS Code → Terminal)
```bat
cd CSE480_Machine_Vision_M1
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.download_data          :: ~800 MB, مرة واحدة بس
python -m pytest -q tests            :: الـ tests
python -m src.main                   :: كل المراحل (~30-60 دقيقة على لابتوب من غير GPU)
```
- بعد أول تشغيل كامل، ممكن تشغّل جزء بس: `python -m src.main --from 8` (بيستخدم الـ features المتخزنة)، أو `python -m src.main --only 13 14` (الرسومات والـ dashboard والـ report).
- الـ demo (بيعيد Table 1.3 في أقل من دقيقة من الـ features المتخزنة): `notebooks/demo_reproduce_table_1_3.ipynb`.
- **مهم:** الـ `features/` والـ `data/splits/` موجودين في الـ repo، فالـ demo والـ notebooks شغالين **من غير ما تنزّل الداتا**. الداتا مطلوبة بس لو هتعيد الـ extraction.
- الـ `data/splits/*.npy` معمولين مرة واحدة. متمسحهمش، وإلا كل النتايج هتتغير.

## هيكل المشروع
```
config/      كل الـ parameters (JSON)، والقيم اللي اتختارت على VAL بتتكتب هنا أوتوماتيك
data/        dataset_index.csv، وsplits/ (index files)، وraw/ (الداتا، مش في git)، وcache/ (مش في git)
src/         الكود (شرح كل ملف في docs/code_explanations.md)
tests/       pytest للـ algorithms اللي مكتوبة من الصفر وللـ matrices
features/    الـ feature matrices (.npy)، والـ labels، والـ image_ids، وvocabularies/، وmrmr/، وfeature_dictionary.json
results/     tables/ (CSV)، وfigures/، وpredictions/، وmetrics/، وcost_analysis/
notebooks/   01–08 لكل مرحلة + demo_reproduce_table_1_3.ipynb
dashboard/   index.html (شرح تفاعلي بالعربي)
docs/        code_explanations.md، وmatrix_evolution.md، وexperiment_log.md، وparameter_justifications.md
report/      milestone1_report.pdf + الـ source (Markdown)
tools/       بناء الـ notebooks وتحويل الـ report لـ PDF
```

## رفع المشروع على GitHub (أول مرة)
1. اعمل repo جديد فاضي على github.com (من غير README) باسم `CSE480_Machine_Vision_M1`.
2. من جوه فولدر المشروع:
```bat
git remote add origin https://github.com/<USERNAME>/CSE480_Machine_Vision_M1.git
git branch -M main
git push -u origin main
git push origin m1-final
```
(الـ repo فيه commit جاهز والـ tag `m1-final` معمول عليه.)

## حاجات محتاجة منكم
- **Individual contributions** في الـ report (`report/milestone1_report_source.md`، section 8): مين عمل إيه.
- لو عايزين الـ cost (Table 1.5) يبقى على لابتوبكم: `python -m src.main --from 12`.
