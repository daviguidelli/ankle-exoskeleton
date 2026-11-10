# Setup on a Mac, from nothing

About 15 minutes. You need an internet connection and nothing else installed.

## 1. Install Python

Go to python.org/downloads, download the latest **macOS installer** for Python 3.12 or newer, open it and click through. Then open the Terminal app and check:

```
python3 --version
```

It must say **3.10 or higher** (3.12 is ideal). If it says 3.9, that's the old Python that comes with macOS, and the libraries will not install on it. Install the new one from python.org, **quit Terminal completely and reopen it**, and check again. If it still says 3.9, use `python3.12` everywhere below instead of `python3`.

## 2. Install VS Code

Go to code.visualstudio.com, download for Mac, drag **Visual Studio Code** into Applications, open it.

## 3. Add the Python extension

In VS Code press **⇧⌘X** (Extensions), search `Python`, install the one by **Microsoft**.

## 4. Open the project

Unzip or copy the `exo_twin` folder somewhere you like (Documents is fine). In VS Code: **File → Open Folder…** and pick `exo_twin`. Click "Yes, I trust the authors".

## 5. Make a private Python environment and install the libraries

Open VS Code's terminal with **⌃`** (it opens in the folder you opened) (control + backtick) and run these one at a time:

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r exo_twin/requirements.txt
```

You should see `(.venv)` at the start of the terminal line. The `pip install` takes a couple of minutes.

Then press **⇧⌘P**, type `Python: Select Interpreter`, and choose the one inside `.venv`.

## 6. Run a step

Open `steps/01_check_install.py` and click the **▶** at the top right. You want to see "All good. Go to step 2."

Then run `02`, `03`, `04` the same way. Each saves a picture into `outputs/`. Click the PNG in the file list on the left to look at it. Open `GUIDE.md` and press **⇧⌘V** to read it with formatting and pictures.

## If something breaks

- **Step 1 fails at the rendering line on the Mac:** copy the whole error message and send it to me. That's the one part I couldn't test on a Mac.
- **`pip install` fails on `mujoco` ("Building wheel for mujoco… error", "MUJOCO_PATH not set"):** the environment was made with Python 3.9. Delete it and redo with a newer Python: `deactivate; rm -rf .venv; python3.12 -m venv .venv; source .venv/bin/activate; python -m pip install --upgrade pip; pip install -r exo_twin/requirements.txt`.
- **`ModuleNotFoundError`:** VS Code is using the wrong Python. Redo the "Select Interpreter" part of step 5.
- **A video step is slow:** it's drawing about 190 frames. 1–2 minutes per speed is normal.

## Put it on GitHub (recommended)

It lets you see every change you make and undo any of them.

1. Make a free account at github.com if you don't have one. Create a **new repository**, name it `exo-twin`, set it to **Private**. The meshes are your lab's CAD, so keep it private unless the lab says otherwise. Don't tick "add a README".
2. In VS Code open the Source Control panel (**⌃⇧G**) and click **Initialize Repository**.
3. Type a message like `first version` in the box, click **Commit**, and say yes to staging all changes. A `.gitignore` is already in the folder so `.venv` and `outputs` stay out.
4. Click **Publish Branch** and pick the repository, or paste the two commands GitHub shows you into the terminal.

From then on: change something in `config.py`, rerun, and if you like the result, commit it with a message saying what you changed. The Source Control panel shows exactly which lines changed.
