# Test React App

A simple React application for testing the ReactWebsiteWrapper with coordinate-based agents.

## Features

This test app includes three tasks:

1. **Click Button** - Simple button click task
2. **Form Fill** - Fill a form with specific name and email
3. **Find Button** - Find and click a specific colored button from a grid

## Running the Test App

### Start the Server

```bash
cd test_react_app
python serve.py
```

The server will start on http://localhost:3000

### View in Browser

Open http://localhost:3000/index.html in your browser to see the interface.

## Testing with ReactWebsiteWrapper

### 1. Start the server (in one terminal):
```bash
cd test_react_app
python serve.py
```

### 2. Test the wrapper (in another terminal):
```bash
cd envs
python test_react_wrapper.py
```

### 3. Run the agent on tasks:

**Single task:**
```bash
python run/agent_loop.py --react --task tasks/click_button.yaml --num-episodes 1
```

**All tasks:**
```bash
python run/agent_loop.py --react --num-episodes 1
```

## Task Configuration

Task definitions are in the `tasks/` directory:

- `click_button.yaml` - Click button task
- `form_fill.yaml` - Form filling task

Each task YAML file specifies:
- URL to navigate to
- Screen size
- Task instruction
- Success detection criteria
- Reset strategy

## Success Detection

Tasks use element-based success detection:
- Success is detected when `.success-message` element appears
- This element is rendered by React when the task is completed correctly

## Architecture

The test app is a single-page React application (no build step required):
- Uses React 18 via CDN
- Uses Babel for JSX transformation in browser
- Pure HTML/CSS/JavaScript (no Node.js build required)
- Task selector allows switching between different tasks

## Customizing Tasks

To add new tasks:

1. Add a new task object to the `tasks` dictionary in `index.html`
2. Create a new task component (like `ClickButtonTask`, `FormFillTask`)
3. Create a YAML file in `tasks/` directory with task configuration
4. Run the agent with the new task
