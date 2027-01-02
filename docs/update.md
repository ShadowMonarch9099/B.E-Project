# Update an older copy of Sakshya (Windows)

For a laptop where an earlier version already worked. Your uploaded documents and your `backend\.env` stay. No earlier copy? Use [setup.md](setup.md).

The main change: answers are now written by a model **on your laptop**, not by an online service. That model is not on GitHub, so a `git pull` alone is not enough.

You need 16 GB of memory and about 10 GB of free disk space.

## 1. Close the old version

Close the windows where the backend and the website are running.

## 2. Get the new version

Open **PowerShell in your project folder**: open the folder in File Explorer, click the address bar, type `powershell`, press Enter. Then run the boxes one at a time:

```powershell
git checkout main
git pull origin main
```

If Git says that your local changes would be overwritten, stop there and send the message to the team. Do not force it, or your changes are lost.

## 3. Add the new packages

```powershell
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

## 4. Download the answer model (about 5 GB, once)

The program that runs the model:

```powershell
$cpu = if ((Get-CimInstance Win32_Processor).Architecture -eq 12) { "arm64" } else { "x64" }
New-Item -ItemType Directory -Force data\models\llama.cpp, data\models\llm | Out-Null
curl.exe -L --fail -o data\models\llama.zip "https://github.com/ggml-org/llama.cpp/releases/download/b13833/llama-b13833-bin-win-cpu-$cpu.zip"
Expand-Archive data\models\llama.zip data\models\llama.cpp -Force
```

The model, Gemma 4 E4B. If the download stops, run the same line again and it continues:

```powershell
curl.exe -L --fail -C - -o data\models\llm\gemma-4-E4B-it-Q4_K_M.gguf "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf"
```

## 5. Check your settings file

Open `backend\.env`, if you have one. If a line starts with `SAKSHYA_LLM_PROVIDER=` or `SAKSHYA_LOCAL_LLM=`, delete that line. Otherwise your questions may still go to an online service, or the model on your laptop may stay off. Your keys can stay; they are not used. Never commit this file.

## 6. Start it

Double-click **`start.bat`** (new). It starts the database, the backend, the answer model and the website, and opens the browser. Leave its black windows open. **`stop.bat`** closes everything.

The first start takes longer: it builds the website and may download another search model or two. After that, the first answer takes about a minute and later ones usually 10 to 30 seconds.

## 7. Check that it works

1. Your old documents are in the list.
2. Ask one a question. The answer must link to a page, and the page must open with the passage marked.
3. Ask something the document does not contain. It must say **Not found**.

**Scanned documents** you added earlier keep their old reading. Delete them and add them again to use the better reading of scanned tables.

## If something goes wrong

| Problem | What to do |
| --- | --- |
| The backend window shows a package or import error | Run `backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-tested.txt`: the exact versions we tested, for Python 3.11 |
| `backend\.venv` does not exist | Do step 4 of [setup.md](setup.md) |
| "The local model is not installed" | Repeat step 4. The `.gguf` file must be in `data\models\llm` |
| "Port is already in use", or another website opens | The old version or another program still uses port 3000, 8000 or 8081. Close it, run `stop.bat`, start again |
| Hindi or Marathi scans come out wrong | Do step 2 of [setup.md](setup.md) |
| Anything else | Send a screenshot of the black window that shows the error |
