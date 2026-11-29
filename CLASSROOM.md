#### How do I demonstrate the project in three minutes?

1. Open **Your returns**. Choose a seed and press **Generate & score requests**. Each seed creates a reproducible population of fictional shoppers. Every row represents a submitted return.
2. Read an order card aloud. The model sees the category, value, stated reason, elapsed days, number of earlier requests and earlier defect claims. The gold badge sends a case to a simulated review queue when its estimated probability reaches or exceeds the chosen cutoff.
3. Turn on **Reveal simulator’s answer key**. Show one false alarm and one missed fraud using the Queue menu. Both mistakes have a cost. Reviewing a legitimate request delays a refund. Clearing a fraudulent one can cost the merchant money.
4. Use **Simulation data** to show how common fraud is in each test population. Open **Features & labels** for a worked example, then **Experiment design** to explain how the model and cutoff were selected before testing.
5. Open **Return evaluation**. Read the confusion matrix at the saved cutoff. Open **Compare models** to show all three candidates on the same test populations. Return to **Review decisions**. Switch to **Weaker signals** and explain why the same frozen model misses a larger share of fraud. Move the exploratory cutoff to demonstrate the workload trade-off.

#### What exactly counts as fraud?

For this experiment, fraud means a simulated intentional misrepresentation in an individual return claim. The simulator draws a hidden yes/no intent separately for each request. A shopper can submit both kinds of claims.

#### How is the answer key generated?

Each shopper receives a hidden random tendency. That tendency influences how many requests they submit and the probability of dishonest intent per request. Higher item values also increase those odds. A random draw sets the true intent. Intent then influences the stated reason and timing. Both honest and dishonest shoppers can report defects and return items late. The history counts only earlier requests in the same shopper’s timeline. These choices are assumptions that create a learnable problem. The numbers have no empirical claim to represent Amazon or Indian retail.

#### Which inputs did the model use most?

Open **Features & labels → Model reliance**. The chart shows how much average precision drops when inputs are shuffled across test requests and the same model scores them again. Shuffling category and value together preserves their catalog relationship. A larger bar means the fitted model relied more on that group in this population. Compare the result with **Patterns in the labels** to distinguish the model’s behaviour from the patterns the simulator generated.

#### How did we prevent leakage?

Six allowlisted request-time fields enter the classifier. The simulator keeps hidden intent, shopper tendency, identifiers and any future activity outside the input matrix. Each training, calibration, validation and test population uses a different seed and fresh shopper identities. The dashboard demonstration uses its own seed range. Preprocessing learns from training data. A separate population calibrates the scores by fitting a logistic mapping from score to observed outcome frequency.

#### Why these models and this threshold?

The base-rate benchmark gives everyone the same score. Logistic regression estimates additive effects. Random forest can capture interactions. Validation average precision selects the model that best ranks simulated positives. We choose its review cutoff by maximizing validation F1, which balances precision and recall. A real operator would need to specify review capacity, refund losses and the cost of delaying legitimate refunds. The exploratory slider shows what another cutoff would do. The original reported cutoff stays fixed.

#### What should I report?

The reference test included 6,473 requests from 2,000 new shoppers. The selected random forest achieved average precision of 0.442 against a base rate of 0.129. Logistic regression achieved 0.435. The small gap between the fitted models gives little reason to claim a decisive advantage for extra complexity. Across 300 bootstrap samples drawn by shopper, the forest’s reference average precision had a 95% interval of 0.405–0.479. This describes uncertainty for one fitted model within this synthetic population.

At the frozen cutoff, review would handle 1,027 requests to catch 447 of 836 simulated frauds. It would delay 580 legitimate requests and miss 389 frauds. In the rarer-fraud experiment precision fell to about 20%. In the weaker-signals experiment recall fell to about 26%. Those two stress tests change the assumptions about frequency and observable behaviour respectively. In **Calibration**, compare the points with the diagonal and check how many requests support each probability band.

#### Could this work for a retailer?

The demonstration establishes that a request can be scored at submission and that the score can prioritize review under specified assumptions. The simulator creates the relationship between behaviour and intent, so an independent seed still shares its underlying assumptions. The data represent submitted requests, and earlier counts begin at the start of the simulated year.

To estimate operational viability, gather de-identified request-time records and independently reviewed claim outcomes, including a representative sample of cases the model clears. Reserve a later period for evaluation, compare against the existing review process at the same capacity, and measure delays, losses and errors in a shadow pilot before influencing refunds. Public returned-versus-kept labels describe a different outcome.

#### Can I reproduce or challenge the result?

Run `python scripts/check_request_experiment.py` after training. It regenerates the reference population and reproduces the saved probabilities. Flipping the hidden answers leaves predictions unchanged. Randomly shuffling the answer key 100 times reduces average precision from 0.442 to a mean of 0.131, near the 0.129 positive rate. This checks that the observed ranking depends on pairing the scores with the correct requests. Real-world validity still requires reviewed retail cases.

#### Who would be accountable for a flagged claim?

The classroom queue ends at a recommendation. A pilot needs a named reviewer to record the evidence, decision, reason for any override and eventual resolution. Link these records to the request, timestamp, model version, inputs, score and cutoff. Give customers a way to challenge an error, restrict access and set a retention period.

#### What would make the queue practical?

Compare it with the retailer’s existing rules at the same daily review capacity. Track confirmed losses avoided, reviewer time and legitimate refund delays. Sample cleared claims too, so missed fraud can be estimated. Verify that all six fields can be reconstructed at submission time, including for first-time shoppers and incomplete histories.

#### What would we monitor after a pilot?

Track input completeness, review volume, confirmed precision and calibration over time and by category and shopper history. Smaller groups need uncertainty estimates. Assign someone to investigate changes and provide a way to revert to the prior review process. These are proposed pilot controls.
