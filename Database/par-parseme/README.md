README
------
This folder contains the data associated with the Par-PARSEME shared task (SemEval 2027). 
Par-PARSEME concerns the task of idiom paraphrasing. 
Systems receive on input a sentence with exactly one idiom, and have to paraphrase it so that the idiom no longer occurs but the meaning of the sentence is kept.

Contents of the folder:

* **Training set** - each subfolder named with the uppercase ISO language code contains the `train.json` file with the training data for the language. All training data are made available to the system authors prior to evaluation. The JSON format of the files is described [here](https://gitlab.com/parseme/corpora/-/wikis/mwe-paraphrasing-data#format-description). The `train.blind.json` files illustrate what the test data will look like.

* **Baseline results** - the baseline results were obtained on the training set (with no fine-tuning), see the [reference paper](https://aclanthology.org/2026.mwe-1.33/) of the pilot for details

* **Tools** - this folder contains the evaluation scripts and the JSON schema for the validation of file formats; see README for the instructions on how to use the scrips

Submissions
--------
Submissions are to be performed on Codabench. There is a limit of submissions per system and of public submissions per system.
Automatic scores (see below) are calculated for each submission on Codabench. The _general leaderboard_ on Codabench shows the ranking of the systems by their automatic quality score (sometimes called performance score), see below. The _auxiliary leaderboard_ (a wiki page outside of Codabench) contains all global and per-language rankings, both automatic and manual.

The final system **ranking** is done on the basis of the **manual cross-language macro-average**. Note that this ranking is not visible on Codabench.

Evaluation plan
--------
The evaluation is done along two axes: **quality** and **diversity**. The evaluation scripts are available in the `tools` folder.

Quality
--------
Quality (also caled performance) is evaluated with two measures:
* **automatic score** - MWE-gated BERT-score, which first checks if at least one of the idiom’s components has been removed; if not,
the score is 0, otherwise the maximum BERTScore [Zhang et al., 2020](https://openreview.net/forum?id=SkeHuCVFDr) between the system’s predictions and the two gold paraphrases is calculated; the BERT model used for BERTScore is ``bert-base-multilingual-cased``
* **manual score** - annotators assign score 0 if the idiom was not removed, and, otherwise, three scores from 0 to 3 for keeping:
  * the sense of the removed idiom (_I_)
  * the sense of the rest of the sentence (_S_)
  * grammaticality/naturalness/register (_G_)
  The final manual score is a weighted average of the 3 scores, with _I_ doubled, normalized to [0, 100].
  
Diversity
--------
Diversity of the predictions is measured, in terms of **novel words**, i.e. those present in the prediction but not in the source sentence. The diversity aspects (and measures) are: 
* variety (number of distinct novel words)
* balance (Shannon evenness of the distribution of novel words)
* variety/balance hybrid (Shannon-Wiener entropy of novel words). 
See [(Scholivet et al., 2026)](https://aclanthology.org/2026.mwe-1.33/) for precise definitions of these measures. 

Diversity is measured **automatically**, no manual evaluation is foreseen.

Global scores
--------
For each language and each of the 5 evaluation measures (MWE-gated BERTScore, manual, variety, balance, hybrid), the scores are averaged across sentences, which yields one score per system per language. No aggregation of these scores is performed. Instead we publish an _auxiliary leaderboard_ with separate rankings for each language and each measure. 

In the _general leaderboard_, systems are ranked according to **MWE-gated BERTScore** macro-averaged across languages. This favours systems that cover all or most of the 13 languages. However, systems covering a restricted subset of languages are also welcome. They fair evaluation is shown, for each language they cover, on the auxiliary leaderboard (linked from the general leader-
board).

As to manual evaluation, it cannot be integrated into Codabench. Manual rankings are published on the auxiliary leaderboard. The cross-language macro-average of the manual score, also published on the auxiliary leaderboard, is the main ranking criterion for the entire shared task.

Both automatic and manual evaluation could prove unscalable is case of a very large number of submissions. To ensure feasibility, we limit the number of systems per team, of submissions per system, and of ranked submissions per system. We adjust the SemEval timeline to leave more time for manual evaluation. If these measures do not suffice, the fallback plan is to randomly select a subset of sentences for each languages, and to manually evaluate system predictions only for this subset.

