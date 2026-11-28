# Real-Time AI Based Crowd Surveillance System

## 1. Project Overview

This project is an AI-based crowd surveillance system that uses YOLOv8, OpenCV, React, and FastAPI for real-time person detection, crowd counting, density estimation, monitoring, and safety management.

## 2. Prerequisites

Install the following software before starting:

- Python 3.10 or later
- Node.js 20.19+ (or 22.12+)
- Git
- Visual Studio Code

## 3. Clone the Repository

Open PowerShell or the VS Code terminal and run:

```powershell
git clone https://github.com/Vinaykumar0912/crowd-final.git
cd crowd-final
```

Open the project in VS Code:

```powershell
code .
```

## 4. Backend Setup

Open a terminal in VS Code.

Move to the backend directory:

```powershell
cd backend
```

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required Python packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the backend server:

```powershell
uvicorn app.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

## 5. Frontend Setup

Open a second terminal in VS Code.

Move to the project root directory:

```powershell
cd ..
```

Install frontend dependencies:

```powershell
npm install
```

Start the frontend development server:

```powershell
npm run dev
```

Open the frontend in your browser:

`http://localhost:5173`

## 6. Database

The backend attempts to connect to MySQL using its configured settings. If MySQL is unavailable, it falls back to a local SQLite database.

The database tables are initialized automatically when the backend starts.

For a separate MySQL setup, configure the database connection settings in the backend before starting the server.

## 7. AI Model

The project uses the YOLOv8n model for person detection.

The Ultralytics package manages model loading. The model weights may need to be downloaded automatically the first time the detector runs, so an internet connection may be required.

## 8. Running the Project

Keep both terminal windows running:

- Terminal 1: FastAPI backend
- Terminal 2: React frontend

Access the application at:

`http://localhost:5173`

## 9. Important Notes

- Do not copy another developer's `.venv` folder.
- Do not copy `node_modules`; install dependencies using npm.
- Each developer should use their own local database.
- Keep personal credentials and environment files private.
- Camera streams and video processing depend on the availability and compatibility of the input source.

## 10. Technology Stack

- Frontend: React, TypeScript, Vite, Tailwind CSS
- Backend: Python, FastAPI
- Database: MySQL / SQLite
- AI Model: YOLOv8n
- Computer Vision: OpenCV
- Communication: REST API and WebSockets




















# React + TypeScript + Vite

This template provides a minimal setup to get React working in Vite with HMR and some Oxlint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the Oxlint configuration

If you are developing a production application, we recommend enabling type-aware lint rules by installing `oxlint-tsgolint` and editing `.oxlintrc.json`:

```json
{
  "$schema": "./node_modules/oxlint/configuration_schema.json",
  "plugins": ["react", "typescript", "oxc"],
  "options": {
    "typeAware": true
  },
  "rules": {
    "react/rules-of-hooks": "error",
    "react/only-export-components": ["warn", { "allowConstantExport": true }]
  }
}
```

See the [Oxlint rules documentation](https://oxc.rs/docs/guide/usage/linter/rules) for the full list of rules and categories.



