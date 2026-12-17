# Failure-Case Analysis

- **Fixed by fine-tuning (Baseline wrong -> Fine-Tuned right):** `2`
- **Regressed by fine-tuning (Baseline right -> Fine-Tuned wrong):** `1`
- **Fine-tuned False Positives:** `1`
- **Fine-tuned False Negatives:** `7`
- **Fine-tuned Parse/Inference Failures:** `0`
- **Baseline Parse/Inference/BBox Failures:** `0`
- **Baseline Response Formats:** `{'plain_text': 23, 'json': 25}` | **Parse Statuses:** `{'partial': 48}`
- **Fine-Tuned Response Formats:** `{'structured_text': 48}` | **Parse Statuses:** `{'valid': 48}`

## Baseline Invalid / Unparsed / Partial Outputs (Sample up to 10)

No baseline invalid/unparsed predictions observed.

## Top Fine-Tuned Failure Cases (False Negatives, False Positives, Parse/Inference Failures)

- **`val_0014_pcb2/Data/Images/Anomaly/050.JPG` (`pcb2`):** GT=`Anomalous` | Pred=`Normal` | status=`valid` | errors=`[]` | image=`pcb2/Data/Images/Anomaly/050.JPG`
- **`val_0020_macaroni2/Data/Images/Anomaly/053.JPG` (`macaroni2`):** GT=`Anomalous` | Pred=`Normal` | status=`valid` | errors=`[]` | image=`macaroni2/Data/Images/Anomaly/053.JPG`
- **`val_0026_capsules/Data/Images/Anomaly/053.JPG` (`capsules`):** GT=`Anomalous` | Pred=`Normal` | status=`valid` | errors=`[]` | image=`capsules/Data/Images/Anomaly/053.JPG`
- **`val_0031_pcb1/Data/Images/Anomaly/067.JPG` (`pcb1`):** GT=`Anomalous` | Pred=`Normal` | status=`valid` | errors=`[]` | image=`pcb1/Data/Images/Anomaly/067.JPG`
- **`val_0069_capsules/Data/Images/Anomaly/031.JPG` (`capsules`):** GT=`Anomalous` | Pred=`Normal` | status=`valid` | errors=`[]` | image=`capsules/Data/Images/Anomaly/031.JPG`
- **`val_0060_pcb2/Data/Images/Normal/0999.JPG` (`pcb2`):** GT=`Normal` | Pred=`Anomalous` | status=`valid` | errors=`[]` | image=`pcb2/Data/Images/Normal/0999.JPG`

## Worst Fine-Tuned Localization IoU Cases (Anomalous GT)

- **`val_0014_pcb2/Data/Images/Anomaly/050.JPG` (`pcb2`):** mean_IoU=`0.000` | GT boxes=`[[414, 166, 425, 330]]` | Pred boxes=`[]` | GT defects=`['missing']` | Pred defects=`[]`
- **`val_0020_macaroni2/Data/Images/Anomaly/053.JPG` (`macaroni2`):** mean_IoU=`0.000` | GT boxes=`[[677, 347, 707, 393]]` | Pred boxes=`[]` | GT defects=`['small chip around edge']` | Pred defects=`[]`
- **`val_0026_capsules/Data/Images/Anomaly/053.JPG` (`capsules`):** mean_IoU=`0.000` | GT boxes=`[[470, 350, 512, 442], [418, 349, 513, 447], [470, 350, 513, 442]]` | Pred boxes=`[]` | GT defects=`['bubble', 'discolor', 'scratch', 'leak']` | Pred defects=`[]`
- **`val_0031_pcb1/Data/Images/Anomaly/067.JPG` (`pcb1`):** mean_IoU=`0.000` | GT boxes=`[[180, 654, 475, 696]]` | Pred boxes=`[]` | GT defects=`['melt']` | Pred defects=`[]`
- **`val_0069_capsules/Data/Images/Anomaly/031.JPG` (`capsules`):** mean_IoU=`0.000` | GT boxes=`[[617, 612, 626, 623], [616, 611, 627, 624]]` | Pred boxes=`[]` | GT defects=`['bubble', 'discolor']` | Pred defects=`[]`

## Cases Fixed by Fine-Tuning (Sample up to 10)

- **`val_0009_pcb4/Data/Images/Anomaly/031.JPG` (`pcb4`):** GT=`Anomalous` | Baseline=`Normal` (`partial`) -> Fine-Tuned=`Anomalous`
- **`val_0107_pcb4/Data/Images/Anomaly/067.JPG` (`pcb4`):** GT=`Anomalous` | Baseline=`Normal` (`partial`) -> Fine-Tuned=`Anomalous`

## Regressions Introduced by Fine-Tuning (All)

- **`val_0060_pcb2/Data/Images/Normal/0999.JPG` (`pcb2`):** GT=`Normal` | Baseline=`Normal` -> Fine-Tuned=`Anomalous` (`valid`)