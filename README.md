# Web Agent for Custom React Websites

Vision-based agent system for interacting with custom React websites using coordinate-based actions.

## 🚀 Quick Start

### 1. Start Test Server
```bash
cd examples/test_app
python serve.py
```

### 2. Run Agent
```bash
python src/run/agent_loop.py --react --task examples/tasks/click_button.yaml --headed
```

That's it! The agent will open a browser, navigate to your website, and complete the task.

## 📁 Project Structure

```
miniwob_test/
├── src/                             # 🔧 Source code
│   ├── agents/                      # Agent implementations
│   ├── envs/                        # Environment wrappers
│   ├── eval/                        # Evaluation & metrics
│   └── run/                         # Execution scripts
├── examples/                        # 📘 Examples & demos
│   ├── tasks/                       # Task definitions (YAML)
│   └── test_app/                    # Test React application
├── tests/                           # 🧪 Tests
│   └── test_react_wrapper.py       # Wrapper tests
├── configs/                         # ⚙️ Configuration
│   └── config.yaml                  # Agent config
├── docs/                            # 📚 Documentation
│   ├── QUICKSTART_REACT.md          # Quick start guide
│   └── ...                          # Other guides
├── old/                             # 🗄️ Legacy files
│   ├── miniwob-plusplus/            # Original MiniWoB++
│   └── miniwob_wrapper.py           # Old wrapper
└── README.md                        # This file
```

## 📚 Documentation

- **New User?** → `QUICKSTART_REACT.md`
- **Full Guide** → `README_REACT_WEBSITES.md`
- **Architecture** → `REACT_WEBSITE_SETUP.md`
- **Implementation** → `IMPLEMENTATION_SUMMARY.md`

## ✨ Features

- ✅ **Any React Website** - Works with localhost or remote URLs
- ✅ **Variable Screen Sizes** - Not limited to fixed dimensions
- ✅ **Visual Indicators** - See where agent clicks (purple circles)
- ✅ **Multiple Success Strategies** - URL, elements, timeout
- ✅ **Multiple Reset Strategies** - Navigate, clear state, restart
- ✅ **High-DPI Support** - Works on Retina displays
- ✅ **Drop-in Compatible** - Agent code unchanged

## 🎯 Example Usage

### Run Single Task
```bash
python src/run/agent_loop.py --react --task examples/tasks/click_button.yaml --headed
```

### Run All Tasks
```bash
python src/run/agent_loop.py --react --num-episodes 5
```

### Create Custom Task
Edit `examples/tasks/my_task.yaml`:
```yaml
task_id: "my-task"
url: "http://localhost:3000"
screen_size: [1024, 768]
instruction: "Click the submit button"
success_conditions:
  type: "element_exists"
  value: ".success-message"
  timeout_seconds: 30
visual_indicators: true
```

Then run:
```bash
python src/run/agent_loop.py --react --task examples/tasks/my_task.yaml --headed
```

## 🔧 Configuration

Edit `configs/config.yaml`:
```yaml
model: "qwen/qwen3-vl-8b-instruct"
coordinate_type: "relative"  # 0-999 grid
max_steps: 30
temperature: 0.0
history_n: 3
```

## 🧪 Testing

```bash
# Test installation
python test_installation.py

# Test wrapper
python tests/test_react_wrapper.py

# Start test server
cd examples/test_app && python serve.py
```

## 🎨 Visual Indicators

Enable in task YAML to see purple circles where agent clicks:
```yaml
visual_indicators: true
```

## 📊 Success Detection

**URL-based:**
```yaml
success_conditions:
  type: "url_contains"
  value: "/success"
```

**Element-based:**
```yaml
success_conditions:
  type: "element_exists"
  value: ".success-message"
```

## 🔄 MiniWoB++ Support

Original MiniWoB++ tasks still work (files moved to `old/`):
```bash
python src/run/agent_loop.py --task click-button --headed
```

## 🚧 Requirements

- Python 3.8+
- Chrome + ChromeDriver
- Dependencies: `pip install -r requirements.txt`

## 📝 License

Same as original MiniWoB++ repository.

---

**Ready to run agents on your React websites!** 🚀

See `README_REACT_WEBSITES.md` for complete documentation.
