# Contributing

Thanks for looking at this project. It is a small repo, so keep changes
small and focused.

## Run it locally
```
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000.

## Run the tests
```
pip install -r requirements-dev.txt
pytest
```
Run the tests before opening a pull request. If you change the model or
the evaluation, rerun `python evaluate.py` and update the numbers in
README.md to match what it measured. Do not type numbers by hand.

## Propose a change
Open an issue first if the change is more than a typo or a small fix.
Then open a pull request against `main` with a short description of what
changed and why. Keep the app a screening aid: it must always say on
every result that it is not a diagnosis.
