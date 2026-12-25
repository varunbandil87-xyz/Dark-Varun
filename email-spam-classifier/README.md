# Email Spam Classifier

A Python example of text classification with Multinomial Naive Bayes. The included CSV contains 18 sample messages, evenly divided between spam and non-spam.

## Run locally

From this directory with Python 3 and pip installed, preferably in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python naive_bayes_spam.py
```

Close the confusion matrix window to see the prediction for a new message. Edit the `new_email` list in the script to try another example.

## How it works

1. Split the messages into 12 training and 6 test examples while preserving the class balance.
2. Learn a vocabulary from training messages only. Convert both sets into word counts.
3. Fit MultinomialNB and compare predictions against the held-out labels.

The included split produced 3 true negatives and 3 true positives. Six test cases are too few to estimate real-world performance. The demo uses short sample messages and does not connect to an inbox.
