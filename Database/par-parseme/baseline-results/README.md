README
------

This folder contains baseline results for the Par-PARSEME shared task proposal, obtained by the `baseline-gpt-oss-120b` system on the training data (with no fine-tuning).

Results are in folders named using the 2-letter code of the corresponding language.
Each CSV file contains one line per sentence with 8 columns: 
* ID of the sentence
* The original sentence (before rephrasing) with the MWE highlighted
* The type of the MWE
* 5 columns with the manual evaluation scores:
  * score_auto_SYSTEM (this one is optional) : MWE-gated BERTScore (previously called "masked bertscore") 
  * I_score_SYSTEM : score for the meaning of the eliminated idiom
  * S_score_SYSTEM : score for the meaning of the rest of the sentence 
  * G_score_SYSTEM : score for the grammaticality, naturalness and register of the paraphrase
  * total_SYSTEM : final manual score, i.e. a weighted sum : (I_score_SYSTEM * 2 + S_score_SYSTEM + G_score_SYSTEM)/4.
    
Predicted paraphrases are in companion JSON files.
Sentence IDs allow to match evaluation results and predicted paraphrases. 

For French (FR), there was a bug in the first baseline evaluation (the idioms were highlighted in the blind files given to systems on input). 
The predictions (json) are now correct but the scores (csv) will be updated.
