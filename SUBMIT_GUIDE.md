# SUBMIT GUIDE — AI for Medicine hackathon, A to Z

Solo entry. Deadline: **Saturday 5 December 2026, 09:45 PKT**
(11:45 PM ET, Friday 4 December). Aim to submit on Friday evening —
do not leave it to Saturday morning.

The project is finished and tested. What is left for you:
1. Push the files to GitHub (about 20 minutes)
2. Record the demo video (about 30 minutes)
3. Fill in the Devpost form and submit (about 20 minutes)

## What is in this package

All files are in the `ai-medicine-hackathon` folder:

| File | What it is |
|---|---|
| `app.py`, `templates/index.html` | The demo web app (shows ROC-AUC, sensitivity, specificity and the model's feature importances) |
| `model.pkl` | The evaluated Random Forest (served by the app) |
| `evaluate.py` | Reruns the full evaluation: 3 models, clinical metrics, single split + 10 seeds |
| `build_data.py` | Rebuilds the dataset from the public UCI archive |
| `data/heart_disease_uci.csv` | The 920-patient dataset |
| `data/heart_disease.zip` | The UCI archive it was built from |
| `results/` | Measured results for all three models: `results.csv`, `multi_seed_results.csv`, `multi_seed_summary.png` |
| `requirements.txt` | Pinned dependencies |
| `run_app.sh` | Shortcut to start the app |
| `README.md` | Repo readme (replaces the old one) |
| `devpost_description.md` | The Devpost description, ready to paste |
| `SUBMIT_GUIDE.md` | This file |
| `working-copy/` | Reference clone of the original repo — **do NOT push this** |

Every number in the README and the Devpost description was measured by
rerunning the code on 3 December 2026. Do not change any number.

## Step 1 — Push to GitHub (20 minutes)

You need Python 3.10 or newer on your laptop, and git.

```bash
# 1. Get the repo on your laptop (skip if you already have it cloned)
git clone https://github.com/malahilghauri-design/heart-disease-decision-tree-random-forest.git
cd heart-disease-decision-tree-random-forest

# 2. Copy the new files from the package folder into the repo folder.
#    Copy everything EXCEPT the working-copy/ folder.
#    On Windows, copy-paste in File Explorer works fine.

# 3. Delete the stale duplicate readme (README.MD is an old copy of
#    README.md with outdated numbers; keep only README.md)
rm README.MD

# 4. Check what changed
git status

# 5. Commit and push
git add -A
git commit -m "Add demo app, local evaluation rerun and hackathon submission files"
git push
```

Then open the repo page on GitHub and check:
- The repo is **Public** (it already is — do not make it private).
- `README.md` shows the new results table (Gradient Boosting 82.61% single-split; Random Forest 78.42% ± 1.64% across 10 seeds).
- `app.py`, `model.pkl`, `evaluate.py`, `requirements.txt` are all there.

## Step 2 — Run the app and check it works (5 minutes)

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser. You should see
"Heart Disease Risk Check". Click **"Load example: higher-risk
patient"**, then **"Check risk"**. You should see **Higher risk,
99.0%**, with a table of the three driving measurements. Then try the
lower-risk example: **Lower risk, 0.0%**. If both work, the app is
ready to record. Press Ctrl+C in the terminal to stop it when done.

If `pip install` is slow, that is normal — scikit-learn is a large
package. Wait for it to finish.

## Step 3 — Record the demo video (30 minutes)

The video must show the project visibly working in the first
60 seconds. Record your laptop screen with your voice. Any of these
works: Windows Game Bar (Win + Alt + R), Mac screenshot tool
(Cmd + Shift + 5, then Record), or OBS Studio (free). Record the
browser window only, at 720p or 1080p. Keep the whole video under
2 minutes.

### Exact script — read this while you record

| Time | What to show | What to say |
|---|---|---|
| 0:00–0:08 | The app homepage | "Hi, I'm Malahil. This is Heart Disease Risk Check — a Random Forest screening aid for heart disease, trained on 920 patients." |
| 0:08–0:20 | Click "Load example: higher-risk patient" — the form fills in | "I'll load a real patient from our held-out test set — a 50-year-old man." |
| 0:20–0:32 | Click "Check risk" — the result appears | "Higher risk, 99% probability — and here are the three measurements that drove it: chest pain type, cholesterol, and max heart rate." |
| 0:32–0:48 | Scroll to the "How it works" note, or show results/multi_seed_summary.png | "We compared Decision Tree, Random Forest and Gradient Boosting. Gradient Boosting won this split at 82.6%, but across 10 random seeds it tied the forest, 78.4% plus or minus 1.6, so the app serves the forest." |
| 0:48–1:00 | Back on the result, point at the disclaimer | "It is a screening aid, not a diagnosis — about 1 in 5 predictions is wrong, so a higher-risk result means get checked. Code, data and the full evaluation are in the repo linked below." |

Tips: record in a quiet room; speak slowly; if you stumble, stop and
re-record that take — do not edit out mistakes with jump cuts, just do
another take. Do a practice run first with the app open. Check the
recording once: the result must be readable on screen.

### Upload the video

Upload to YouTube as **Unlisted** (not Private — Devpost cannot see
Private videos, and Public is fine too but Unlisted is enough).
Title: "Heart Disease Risk Check — AI for Medicine Hackathon".
Copy the video URL — you need it for Devpost.

## Step 4 — Submit on Devpost (20 minutes)

Go to https://ai-for-medicine.devpost.com/ and click
"Submit a project" (or "Enter submission"). Fill in:

- **Project title:** Heart Disease Risk Check: Decision Tree vs Random Forest vs Gradient Boosting
- **Tagline:** A Random Forest screening aid for heart disease risk,
  evaluated on 920 patients across 10 random seeds.
- **Description:** open `devpost_description.md`, copy everything
  from "## The problem" to the end of "## Attribution", and paste it
  in. (Skip the first two lines — the title and tagline go in their
  own fields.)
- **Video URL:** paste your YouTube link.
- **Repository URL:**
  https://github.com/malahilghauri-design/heart-disease-decision-tree-random-forest
- **Built with:** Python, scikit-learn, Flask, pandas
- **Team:** just yourself (solo).
- **Prize tracks:** leave the defaults — the Grand Prize is judged on
  the four criteria; the other certificates are picked by the panel.

Before you press Submit, check this list:
- [ ] Repo link opens and is public
- [ ] Video plays and shows the result in the first 60 seconds
- [ ] Description contains the Evaluation section with the numbers
- [ ] Description contains "Who benefits, and who could be harmed"
- [ ] No number in the description was typed by hand — all came from
      `devpost_description.md`

Press **Submit**. Devpost shows a confirmation — take a screenshot
of it. You can still edit the submission until the deadline.

## Step 5 — After submitting

- Tell me it is submitted and I will record it as done.
- Do not delete the repo or the video — judges may open them later.
- Prizes are certificates only (no cash). Every finalist gets a
  participation certificate; winners get a track certificate.

## If something goes wrong

- **App won't start:** check the terminal for the error. Most common
  cause is a missing install — run `pip install -r requirements.txt`
  again and read the last lines of the output.
- **"Check risk" shows an error:** a field is empty or out of range.
  Use the "Load example" button instead of typing values by hand.
- **Push rejected:** run `git pull` first, then push again.
- **Video upload slow:** lower the recording to 720p and re-upload.
  Do not wait until Saturday morning for the upload.
- **Devpost form error:** check the video URL is Unlisted/Public and
  the repo URL is exactly the GitHub link above.
