# EcomPolice

EcomPolice scores individual e-commerce return requests for review. A simulator supplies a hidden fraudulent or legitimate outcome for each request. The dashboard lets you inspect a prediction, reveal the simulated outcome, and measure how often the model catches fraud or delays a legitimate return.

## Run the classroom dashboard

From the project folder, activate your Python environment and run these commands.

```bash
python -m pip install -r requirements-classroom.txt
streamlit run app.py
```

The dashboard loads the saved experiment from `artifacts/models/return_request_v2.joblib`. If that file is missing, the dashboard offers **Build the classroom experiment**. To rebuild it or reproduce the reference test, run the following commands from the same environment.

```bash
python scripts/run_request_experiment.py
python scripts/check_request_experiment.py
```

## Present the experiment

| Sidebar page | Question it answers |
|---|---|
| Your returns | Which requests would go to review in a fresh simulation? Reveal the answer key to inspect mistakes. |
| Simulation data | Explore monthly volume, category and reason counts, value distributions, box and scatter plots, and numeric correlations across three test populations. |
| Features & labels | Compare reason and timing by simulated outcome, then trace a caught case, false alarm, missed fraud or correct clearance back to its six inputs and earlier requests. |
| Experiment design | How are training, calibration, model selection and independent testing separated? |
| Return evaluation | Inspect the confusion matrix, score distributions, precision–recall and ROC curves, calibration plot, and comparison across models and test populations. |
| FAQ's | How can I explain the findings, assumptions and limits to an instructor? |

The test populations establish performance under the simulator’s assumptions. Estimating performance for a retailer would require independently reviewed outcomes on real submitted claims. The [FAQ's](CLASSROOM.md) gives a short demo and answers likely instructor questions.

## Final model and results

The final random forest uses 140 trees and a minimum of 32 requests per leaf. Increasing the minimum from 16 to 32 raised validation average precision from 0.4192 to 0.4200 and seed-107 test average precision from 0.4490 to 0.4549. Run `python scripts/compare_leaf_sizes.py` to repeat the comparison after building the experiment.

At the validation-selected 20.2% cutoff, the final forest flagged 1,289 of 6,473 reference requests, catching 510 frauds with 779 false alarms. Precision was 39.6%, recall 61.0% and accuracy 82.9%. The FAQ covers the comparison with clearing every request, the train–test gap, and performance under changed simulation conditions.

In **Return evaluation → Equal review budget**, compare both forests on identical queues. At 1,027 reviews, leaf 32 caught two more frauds (449 versus 447). At 1,289 it caught three fewer (510 versus 513). The larger workload explains the gain in total catches on this reference sample. The leaf-size comparison script also regenerates the table from the ranked scores, breaking ties by request ID.

## Readiness for retail use

The classroom workflow covers simulation, training, calibration, independent synthetic testing and review-queue scoring. Operational validation requires adjudicated retail outcomes, a later test period, and comparison with current review rules at equal capacity. A pilot also needs verified request-time feeds, reviewer decisions and appeals, versioned audit records, and monitoring for missing inputs or changing error rates. The FAQ explains these next steps.

## Verify a build

```bash
python scripts/check_request_experiment.py
PYTHONPATH=src python -m unittest discover -s tests
```

<details>
<summary>Background study files</summary>

The earlier order and customer study is preserved in the notebooks, processed CSVs and reports. Its customer-level scenario labels belong to a separate experiment. The classroom dashboard runs from the saved return-request experiment alone.

- [Order dataset and preprocessing notebooks](notebooks/synthetic_pipeline/)
- [Dataset validation notebook](notebooks/ml/06_ml_dataset_validation.ipynb)
- Historical audit and evaluation reports are generated locally under `reports/`.

</details>
