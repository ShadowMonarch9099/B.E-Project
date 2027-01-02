# Set up Sakshya on a Windows laptop

Follow the steps in order. You do this once; afterwards you only double-click `start.bat`.

**You need**
- Windows 10 or 11
- 16 GB of memory (with less, use the smaller model in step 5; 8 GB is probably too little)
- About 30 GB of free disk space
- A good internet connection: about 13 GB is downloaded in total

Run the commands in **PowerShell**: press Start, type `PowerShell`, press Enter. Copy one box at a time and wait until it finishes.

> **Already have an older copy?** Use [update.md](update.md) instead. It is much shorter.

## 1. Install the programs

```powershell
winget install -e --id Git.Git
winget install -e --id Python.Python.3.11 --architecture x64
winget install -e --id OpenJS.NodeJS.22
winget install -e --id Microsoft.VCRedist.2015+.x64
winget install -e --id Docker.DockerDesktop
```

If a program is already installed, winget says so and you can go on. Python must be **3.11, 64-bit (x64)**, also on a Snapdragon laptop.

**Restart the laptop.** Then open Docker Desktop once, accept its terms, and wait until it says the engine is running. You do not need a Docker account.

## 2. Install Tesseract, which reads scanned pages

Download the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and run it. Keep the default folder.

**Important:** on the *Choose Components* page, open **Additional language data** and tick **Hindi** and **Marathi**. Check it afterwards:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```

The list must show `eng`, `hin` and `mar`. If not, run the installer again.

To upload Word files you also need Microsoft Word or [LibreOffice](https://www.libreoffice.org/download/).

## 3. Get the project

```powershell
cd $HOME
git clone https://github.com/ShadowMonarch9099/B.E-Project.git Sakshya
cd Sakshya
```

This makes the folder `C:\Users\<you>\Sakshya`. Keep it outside OneDrive, so that the large files are not synced.

## 4. Install the packages

Stay in the project folder:

```powershell
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-tested.txt
```

This can take several minutes. Use `requirements-tested.txt`, not `requirements.txt`: it holds the exact versions Sakshya was tested with. The website's own packages are installed by `start.bat` the first time.

## 5. Download the answer model

The program that runs the model:

```powershell
$cpu = if ((Get-CimInstance Win32_Processor).Architecture -eq 12) { "arm64" } else { "x64" }
New-Item -ItemType Directory -Force data\models\llama.cpp, data\models\llm | Out-Null
curl.exe -L --fail -o data\models\llama.zip "https://github.com/ggml-org/llama.cpp/releases/download/b13833/llama-b13833-bin-win-cpu-$cpu.zip"
Expand-Archive data\models\llama.zip data\models\llama.cpp -Force
```

The model, Gemma 4 E4B (5 GB). If the download stops, run the same line again and it continues:

```powershell
curl.exe -L --fail -C - -o data\models\llm\gemma-4-E4B-it-Q4_K_M.gguf "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf"
```

**Less than 16 GB of memory?** Download this smaller model (3.1 GB) *instead*. It is faster, but it refuses less reliably when the document has no answer, and the results in our report are for E4B.

```powershell
curl.exe -L --fail -C - -o data\models\llm\gemma-4-E2B-it-Q4_K_M.gguf "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf"
```

## 6. Start it

Double-click **`start.bat`**. Three black windows open; leave them open. The browser then opens `http://localhost:3000`.

**The first start is slow.** Sakshya downloads about 5 GB more (search, language and translation models). The top of the page says "Getting ready…" until this is done. Later starts are much quicker.

No API key is needed: answers are written on your laptop.

To close Sakshya, double-click **`stop.bat`**. Your documents stay.

## 7. Check that it works

1. Add a short PDF and wait until it is read.
2. Ask "What is this document about?" The first answer takes about a minute, later ones usually 10 to 30 seconds.
3. Click the page label after the answer. The page must open with the passage marked.
4. Ask something the document does not contain. It must say **Not found**.

## If something goes wrong

| Problem | What to do |
| --- | --- |
| `winget` is not recognised | Install "App Installer" from the Microsoft Store |
| `py` or `git` is not recognised | Close PowerShell, open it again; if that fails, restart |
| Docker does not start, or mentions virtualization or WSL | Run `wsl --update` in PowerShell and restart. If it still fails, switch on virtualization in the BIOS |
| "Port is already in use", or another website opens | Another program uses port 3000, 8000, 8081 or 5433. Close it and start again |
| "The local model is not installed" | Repeat step 5. The `.gguf` file must be in `data\models\llm` |
| Scanned Hindi or Marathi pages come out wrong | Repeat the language check in step 2 |
| Very slow answers | Close the browser's other tabs and other programs, plug in the charger |
| Anything else | Send a screenshot of the black window that shows the error |

Documents do not come with the project: each laptop has its own. Never share or commit `backend\.env`, which can hold private keys.
