using System;
using System.Diagnostics;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using System.Reflection;
using System.Security.Cryptography;

[assembly: AssemblyTitle("Vertyshka_AI")]
[assembly: AssemblyProduct("Vertyshka_AI")]
[assembly: AssemblyCompany("Vertyshka_AI")]
[assembly: AssemblyDescription("Локальная языковая модель на Rust и CUDA/cuBLAS")]
[assembly: AssemblyVersion("1.0.1.0")]
[assembly: AssemblyFileVersion("1.0.1.0")]

namespace GPTDesktop
{
    public sealed class MainForm : Form
    {
        private static readonly Color Bg = Color.FromArgb(11, 17, 25);
        private static readonly Color PanelBg = Color.FromArgb(18, 27, 38);
        private static readonly Color PanelAlt = Color.FromArgb(23, 34, 47);
        private static readonly Color Accent = Color.FromArgb(66, 153, 225);
        private static readonly Color TextMain = Color.FromArgb(232, 238, 245);
        private static readonly Color TextMuted = Color.FromArgb(143, 158, 177);
        private static readonly Color Green = Color.FromArgb(86, 190, 132);
        private static readonly Color Red = Color.FromArgb(235, 105, 105);

        private RichTextBox output;
        private TextBox input;
        private Label status;
        private Label modeLabel;
        private Process engine;
        private StreamWriter engineInput;
        private bool closing;
        private bool closeAllowed;
        private readonly bool fullMode;
        private readonly string baseDir = AppDomain.CurrentDomain.BaseDirectory;

        public MainForm(bool full)
        {
            fullMode = full;
            Text = "Vertyshka_AI 1.0.1 — локальный ИИ";
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(900, 620);
            Size = new Size(1180, 780);
            BackColor = Bg;
            ForeColor = TextMain;
            Font = new Font("Segoe UI", 9F);
            BuildLayout();
            Shown += delegate
            {
                AppendLog("Vertyshka_AI 1.0.1 готовится к запуску.\r\n", Accent);
                AppendLog("Подсказка: напиши сообщение внизу или используй действия слева.\r\n\r\n", TextMuted);
                StartEngine();
            };
            FormClosing += OnFormClosing;
        }

        private void BuildLayout()
        {
            var root = new TableLayoutPanel();
            root.Dock = DockStyle.Fill;
            root.Margin = new Padding(0);
            root.Padding = new Padding(0);
            root.ColumnCount = 2;
            root.RowCount = 1;
            root.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 250));
            root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            Controls.Add(root);

            var sidebar = BuildSidebar();
            root.Controls.Add(sidebar, 0, 0);

            var main = new TableLayoutPanel();
            main.Dock = DockStyle.Fill;
            main.Margin = new Padding(0);
            main.Padding = new Padding(0);
            main.ColumnCount = 1;
            main.RowCount = 3;
            main.RowStyles.Add(new RowStyle(SizeType.Absolute, 88));
            main.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            main.RowStyles.Add(new RowStyle(SizeType.Absolute, 132));
            root.Controls.Add(main, 1, 0);

            main.Controls.Add(BuildTopBar(), 0, 0);
            main.Controls.Add(BuildChatArea(), 0, 1);
            main.Controls.Add(BuildInputArea(), 0, 2);
        }

        private Control BuildSidebar()
        {
            var side = new Panel();
            side.Dock = DockStyle.Fill;
            side.BackColor = PanelBg;
            side.Padding = new Padding(16, 18, 16, 12);

            var layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.ColumnCount = 1;
            layout.RowCount = 3;
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 104));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 42));
            side.Controls.Add(layout);

            var brand = new Panel();
            brand.Dock = DockStyle.Fill;
            var logo = new Label();
            logo.Text = "VERTYSHKA";
            logo.Font = new Font("Segoe UI", 26F, FontStyle.Bold);
            logo.ForeColor = Accent;
            logo.Location = new Point(2, 0);
            logo.AutoSize = true;
            brand.Controls.Add(logo);

            var caption = new Label();
            caption.Text = "AI 1.0.1 • LOCAL WORKSPACE";
            caption.Font = new Font("Segoe UI", 8F, FontStyle.Bold);
            caption.ForeColor = TextMuted;
            caption.Location = new Point(5, 48);
            caption.AutoSize = true;
            brand.Controls.Add(caption);

            var mode = new Label();
            mode.Text = fullMode ? "FULL • 2K CONTEXT" : "POCKET • 2K CONTEXT";
            mode.Font = new Font("Segoe UI", 8F, FontStyle.Bold);
            mode.ForeColor = Green;
            mode.Location = new Point(5, 72);
            mode.AutoSize = true;
            brand.Controls.Add(mode);
            layout.Controls.Add(brand, 0, 0);

            var actions = new FlowLayoutPanel();
            actions.Dock = DockStyle.Fill;
            actions.FlowDirection = FlowDirection.TopDown;
            actions.WrapContents = false;
            actions.AutoScroll = true;
            actions.Padding = new Padding(0, 2, 4, 4);
            actions.BackColor = PanelBg;
            layout.Controls.Add(actions, 0, 1);

            AddSection(actions, "ОБУЧЕНИЕ");
            AddAction(actions, "▶  Обучить · 500 шагов", delegate { SendCommand("обучи 500"); }, Accent);
            AddAction(actions, "Диалоговое SFT · 1000", delegate { SendCommand("sft"); }, PanelAlt);
            AddAction(actions, "↶  Откатить последнее SFT", delegate { SendCommand("/откат-sft"); }, PanelAlt);
            AddAction(actions, "Локальный API · 8000", delegate { SendCommand("api 8000"); }, PanelAlt);
            AddAction(actions, "↻  Продолжить · 200", delegate { SendCommand("/переучи 200"); }, PanelAlt);
            AddAction(actions, "■  Остановить обучение", delegate { SendCommand("стоп"); }, PanelAlt);

            AddSection(actions, "ПРОВЕРКА");
            AddAction(actions, "✓  Все тесты", delegate { SendCommand("тест"); }, PanelAlt);
            AddAction(actions, "Я  Тест русского", delegate { SendCommand("тест русский"); }, PanelAlt);
            AddAction(actions, "▤  Статистика модели", delegate { SendCommand("/статистика"); }, PanelAlt);

            AddSection(actions, "ФАЙЛЫ И МОДЕЛЬ");
            AddAction(actions, "Сохранить веса", delegate { SendCommand("/сохранить"); }, PanelAlt);
            var export = AddAction(actions, fullMode ? "Экспорт недоступен в FULL" : "Экспортировать GGUF",
                delegate { SendCommand("экспорт model.gguf"); }, PanelAlt);
            if (fullMode)
            {
                export.Enabled = false;
                export.ForeColor = TextMuted;
            }
            AddAction(actions, "Подключить / запустить", delegate { StartEngine(); }, PanelAlt);
            AddAction(actions, "Помощь", delegate { SendCommand("помощь"); }, PanelAlt);
            AddAction(actions, "Очистить окно", delegate { output.Clear(); }, PanelAlt);

            var footer = new Label();
            footer.Dock = DockStyle.Fill;
            footer.Text = "Vertyshka_AI 1.0.1 • локальный режим";
            footer.TextAlign = ContentAlignment.MiddleLeft;
            footer.Font = new Font("Segoe UI", 8F);
            footer.ForeColor = TextMuted;
            layout.Controls.Add(footer, 0, 2);
            return side;
        }

        private void AddSection(Control parent, string title)
        {
            var label = new Label();
            label.Text = title;
            label.Width = 208;
            label.Height = 27;
            label.Margin = new Padding(2, 14, 2, 2);
            label.TextAlign = ContentAlignment.BottomLeft;
            label.Font = new Font("Segoe UI", 8F, FontStyle.Bold);
            label.ForeColor = TextMuted;
            parent.Controls.Add(label);
        }

        private Button AddAction(Control parent, string title, EventHandler click, Color background)
        {
            var button = new Button();
            button.Text = title;
            button.Width = 208;
            button.Height = 39;
            button.Margin = new Padding(0, 3, 0, 3);
            button.TextAlign = ContentAlignment.MiddleLeft;
            button.Padding = new Padding(10, 0, 4, 0);
            button.Font = new Font("Segoe UI", 9F, FontStyle.Bold);
            button.ForeColor = TextMain;
            button.BackColor = background;
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderSize = 1;
            button.FlatAppearance.BorderColor = Color.FromArgb(42, 57, 75);
            button.FlatAppearance.MouseOverBackColor = Color.FromArgb(37, 55, 74);
            button.Cursor = Cursors.Hand;
            button.Click += click;
            parent.Controls.Add(button);
            return button;
        }

        private Control BuildTopBar()
        {
            var top = new Panel();
            top.Dock = DockStyle.Fill;
            top.BackColor = Bg;
            top.Padding = new Padding(24, 14, 24, 8);

            var title = new Label();
            title.Text = "Рабочее пространство";
            title.Font = new Font("Segoe UI", 17F, FontStyle.Bold);
            title.ForeColor = TextMain;
            title.Location = new Point(24, 12);
            title.AutoSize = true;
            top.Controls.Add(title);

            var subtitle = new Label();
            subtitle.Text = "Чат, обучение и диагностика локальной Rust-модели";
            subtitle.Font = new Font("Segoe UI", 9F);
            subtitle.ForeColor = TextMuted;
            subtitle.Location = new Point(26, 48);
            subtitle.AutoSize = true;
            top.Controls.Add(subtitle);

            modeLabel = new Label();
            modeLabel.Text = fullMode ? "FULL • 50.34M • CTX 2K" : "POCKET • 49.16M • CTX 2K";
            modeLabel.Font = new Font("Segoe UI", 8F, FontStyle.Bold);
            modeLabel.ForeColor = Accent;
            modeLabel.AutoSize = true;
            modeLabel.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            modeLabel.Location = new Point(Width - 360, 20);
            top.Controls.Add(modeLabel);

            status = new Label();
            status.Text = "●  Запуск модели...";
            status.Font = new Font("Segoe UI", 9F, FontStyle.Bold);
            status.ForeColor = TextMuted;
            status.AutoSize = true;
            status.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            status.Location = new Point(Width - 240, 46);
            top.Controls.Add(status);

            top.Resize += delegate
            {
                modeLabel.Left = Math.Max(340, top.ClientSize.Width - modeLabel.Width - 26);
                status.Left = Math.Max(340, top.ClientSize.Width - status.Width - 26);
            };
            return top;
        }

        private Control BuildChatArea()
        {
            var host = new Panel();
            host.Dock = DockStyle.Fill;
            host.Padding = new Padding(18, 4, 18, 8);
            host.BackColor = Bg;

            var card = new Panel();
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(14);
            card.BackColor = PanelBg;
            host.Controls.Add(card);

            output = new RichTextBox();
            output.Dock = DockStyle.Fill;
            output.ReadOnly = true;
            output.BorderStyle = BorderStyle.None;
            output.BackColor = PanelBg;
            output.ForeColor = TextMain;
            output.Font = new Font("Consolas", 10F);
            output.WordWrap = true;
            output.DetectUrls = false;
            output.HideSelection = false;
            output.ScrollBars = RichTextBoxScrollBars.Vertical;
            card.Controls.Add(output);

            return host;
        }

        private Control BuildInputArea()
        {
            var host = new Panel();
            host.Dock = DockStyle.Fill;
            host.BackColor = Bg;
            host.Padding = new Padding(18, 4, 18, 16);

            var card = new Panel();
            card.Dock = DockStyle.Fill;
            card.BackColor = PanelBg;
            card.Padding = new Padding(12, 10, 12, 10);
            host.Controls.Add(card);

            var hint = new Label();
            hint.Text = "СООБЩЕНИЕ  ·  ENTER — ОТПРАВИТЬ, SHIFT+ENTER — НОВАЯ СТРОКА";
            hint.Dock = DockStyle.Top;
            hint.Height = 20;
            hint.Font = new Font("Segoe UI", 8F, FontStyle.Bold);
            hint.ForeColor = TextMuted;
            card.Controls.Add(hint);

            var row = new TableLayoutPanel();
            row.Dock = DockStyle.Fill;
            row.ColumnCount = 2;
            row.RowCount = 1;
            row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            row.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 124));
            row.Padding = new Padding(0, 7, 0, 0);
            card.Controls.Add(row);

            input = new TextBox();
            input.Dock = DockStyle.Fill;
            input.Multiline = true;
            input.AcceptsReturn = true;
            input.ScrollBars = ScrollBars.Vertical;
            input.BorderStyle = BorderStyle.FixedSingle;
            input.BackColor = PanelAlt;
            input.ForeColor = TextMain;
            input.Font = new Font("Segoe UI", 10F);
            input.Margin = new Padding(0, 0, 10, 0);
            input.KeyDown += OnInputKeyDown;
            row.Controls.Add(input, 0, 0);

            var send = new Button();
            send.Text = "Отправить  ➤";
            send.Dock = DockStyle.Fill;
            send.Margin = new Padding(0);
            send.Font = new Font("Segoe UI", 9F, FontStyle.Bold);
            send.BackColor = Accent;
            send.ForeColor = Color.White;
            send.FlatStyle = FlatStyle.Flat;
            send.FlatAppearance.BorderSize = 0;
            send.Cursor = Cursors.Hand;
            send.Click += delegate { SendInput(); };
            row.Controls.Add(send, 1, 0);
            return host;
        }


        private string FindCudaBin()
        {
            var pairs = new[]
            {
                new[] { "cudart64_13.dll", "cublas64_13.dll" },
                new[] { "cudart64_12.dll", "cublas64_12.dll" },
                new[] { "cudart64_110.dll", "cublas64_11.dll" },
                new[] { "cudart64_102.dll", "cublas64_10.dll" },
                new[] { "cudart64_101.dll", "cublas64_10.dll" }
            };
            var candidates = new List<string>();
            string cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
            if (!String.IsNullOrEmpty(cudaPath))
            {
                candidates.Add(Path.Combine(cudaPath, "bin"));
                candidates.Add(Path.Combine(cudaPath, "bin", "x64"));
            }

            string programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
            string cudaRoot = Path.Combine(programFiles, "NVIDIA GPU Computing Toolkit", "CUDA");
            try
            {
                if (Directory.Exists(cudaRoot))
                {
                    var versions = Directory.GetDirectories(cudaRoot, "v*");
                    Array.Sort(versions, StringComparer.OrdinalIgnoreCase);
                    Array.Reverse(versions);
                    foreach (string version in versions)
                    {
                        candidates.Add(Path.Combine(version, "bin"));
                        candidates.Add(Path.Combine(version, "bin", "x64"));
                    }
                }
            }
            catch { }

            string currentPath = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string entry in currentPath.Split(Path.PathSeparator))
            {
                string clean = entry.Trim().Trim('"');
                if (!String.IsNullOrEmpty(clean))
                    candidates.Add(clean);
            }

            foreach (string candidate in candidates)
            {
                if (!Directory.Exists(candidate)) continue;
                foreach (string[] pair in pairs)
                {
                    if (File.Exists(Path.Combine(candidate, pair[0])) &&
                        File.Exists(Path.Combine(candidate, pair[1])))
                        return candidate;
                }
            }
            return null;
        }

        private string ResolveEmbeddedEngine()
        {
            string fallback = Path.Combine(baseDir, "gpt_cuda.exe");
            byte[] engineBytes = null;

            Assembly assembly = Assembly.GetExecutingAssembly();
            using (Stream resource = assembly.GetManifestResourceStream("VertyshkaEngine"))
            {
                if (resource != null)
                {
                    using (MemoryStream memory = new MemoryStream())
                    {
                        resource.CopyTo(memory);
                        engineBytes = memory.ToArray();
                    }
                }
            }

            // Backward compatibility: allow old source folders that still contain gpt_cuda.exe.
            if (engineBytes == null)
            {
                if (File.Exists(fallback)) return fallback;
                throw new FileNotFoundException(
                    "Внутри Vertyshka_AI.exe нет встроенного Rust-движка. Пересобери приложение через build_desktop.ps1.",
                    fallback);
            }

            string hash;
            using (SHA256 sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(engineBytes);
                StringBuilder hex = new StringBuilder(digest.Length * 2);
                foreach (byte value in digest) hex.Append(value.ToString("x2"));
                hash = hex.ToString();
            }

            string localRoot = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string engineDir = Path.Combine(localRoot, "Vertyshka_AI", "engines", hash);
            Directory.CreateDirectory(engineDir);
            string target = Path.Combine(engineDir, "gpt_cuda.exe");

            bool cachedEngineValid = false;
            if (File.Exists(target))
            {
                try
                {
                    using (FileStream cached = File.OpenRead(target))
                    using (SHA256 sha = SHA256.Create())
                    {
                        byte[] digest = sha.ComputeHash(cached);
                        StringBuilder actual = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) actual.Append(value.ToString("x2"));
                        cachedEngineValid = String.Equals(actual.ToString(), hash, StringComparison.OrdinalIgnoreCase);
                    }
                }
                catch { cachedEngineValid = false; }
            }

            if (!cachedEngineValid)
            {
                string temporary = target + "." + Process.GetCurrentProcess().Id.ToString() + ".tmp";
                try
                {
                    File.WriteAllBytes(temporary, engineBytes);
                    if (File.Exists(target)) File.Delete(target);
                    File.Move(temporary, target);
                }
                finally
                {
                    try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
                }
            }
            return target;
        }

        private void StartEngine()
        {
            try
            {
                if (engine != null && !engine.HasExited)
                {
                    SetStatus("●  Модель уже запущена", Green);
                    return;
                }
            }
            catch { }

            string exe;
            try
            {
                exe = ResolveEmbeddedEngine();
            }
            catch (Exception ex)
            {
                SetStatus("●  Не найден встроенный движок", Red);
                AppendLog("Не удалось подготовить Rust-движок: " + ex.Message + "\r\n", Red);
                return;
            }

            try
            {
                string cudaBin = FindCudaBin();
                if (String.IsNullOrEmpty(cudaBin))
                {
                    SetStatus("●  Не найден CUDA Runtime/cuBLAS", Red);
                    AppendLog("Не найдены совместимые cudart64_*.dll и cublas64_*.dll. Установи CUDA Toolkit с компонентом cuBLAS или добавь его bin в CUDA_PATH/PATH.\r\n", Red);
                    return;
                }
                string currentPath = Environment.GetEnvironmentVariable("PATH") ?? "";
                Environment.SetEnvironmentVariable("PATH", cudaBin + Path.PathSeparator + currentPath);

                SetStatus("●  Запускаю движок...", TextMuted);
                var psi = new ProcessStartInfo();
                psi.FileName = exe;
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardInput = true;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;

                var started = new Process();
                started.StartInfo = psi;
                started.EnableRaisingEvents = true;
                started.Exited += delegate
                {
                    SetStatus("●  Движок остановлен", Red);
                    AppendLog("\r\n[Движок завершил работу]\r\n", TextMuted);
                };

                if (!started.Start())
                    throw new Exception("Windows не смогла запустить gpt_cuda.exe");

                engine = started;
                engineInput = new StreamWriter(started.StandardInput.BaseStream, new UTF8Encoding(false));
                engineInput.AutoFlush = true;
                StartReader(started.StandardOutput, TextMain);
                StartReader(started.StandardError, Color.FromArgb(226, 174, 105));
                SetStatus("●  Модель запущена", Green);
                AppendLog("Встроенный Rust-движок запущен из локального кеша. Читаю его вывод ниже.\r\n", Green);
            }
            catch (Exception ex)
            {
                SetStatus("●  Ошибка запуска", Red);
                AppendLog("Не удалось запустить модель: " + ex.Message + "\r\n", Red);
            }
        }

        private void StartReader(StreamReader reader, Color color)
        {
            var thread = new Thread(delegate()
            {
                char[] buffer = new char[2048];
                try
                {
                    int count;
                    while ((count = reader.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        AppendLog(new string(buffer, 0, count), color);
                    }
                }
                catch (ObjectDisposedException) { }
                catch (Exception ex)
                {
                    AppendLog("\r\n[Ошибка чтения вывода]: " + ex.Message + "\r\n", Red);
                }
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void AppendLog(string text, Color color)
        {
            if (IsDisposed || !IsHandleCreated) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { AppendLog(text, color); }); }
                catch { }
                return;
            }
            try
            {
                output.SelectionStart = output.TextLength;
                output.SelectionLength = 0;
                output.SelectionColor = color;
                output.AppendText(text);
                output.SelectionColor = TextMain;
                if (output.TextLength > 600000)
                {
                    output.Select(0, 150000);
                    output.SelectedText = "[Начало старого журнала удалено]\r\n";
                }
                output.SelectionStart = output.TextLength;
                output.ScrollToCaret();
            }
            catch { }
        }

        private void SetStatus(string text, Color color)
        {
            if (IsDisposed || !IsHandleCreated) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { SetStatus(text, color); }); }
                catch { }
                return;
            }
            status.Text = text;
            status.ForeColor = color;
        }

        private void SendCommand(string command)
        {
            if (engine == null)
            {
                StartEngine();
            }
            try
            {
                if (engine == null || engine.HasExited || engineInput == null)
                {
                    AppendLog("Команда не отправлена: движок не запущен. Нажми «Подключить / запустить».\r\n", Red);
                    return;
                }
                engineInput.WriteLine(command);
                engineInput.Flush();
                AppendLog("\r\n> " + command + "\r\n", Accent);
            }
            catch (Exception ex)
            {
                SetStatus("●  Ошибка отправки", Red);
                AppendLog("Не удалось отправить команду: " + ex.Message + "\r\n", Red);
            }
        }

        private bool IsEngineCommand(string lower)
        {
            return lower == "обучи" || lower.StartsWith("обучи ") ||
                lower == "чат" || lower.StartsWith("чат ") || lower == "chat" || lower.StartsWith("chat ") ||
                lower.StartsWith("обучить") || lower.StartsWith("train") ||
                lower.StartsWith("/переучи") || lower.StartsWith("переучи") ||
                lower.StartsWith("сгенерируй") || lower.StartsWith("generate") ||
                lower.StartsWith("запомни ") || lower.StartsWith("не так ") ||
                lower == "тест" || lower.StartsWith("тест ") || lower == "sft" || lower.StartsWith("sft ") || lower == "/sft" || lower.StartsWith("/sft ") ||
                lower == "api" || lower.StartsWith("api ") || lower == "/api" || lower.StartsWith("/api ") ||
                lower.StartsWith("экспорт") || lower == "статистика" ||
                lower == "/статистика" || lower == "сохранить" ||
                lower == "/сохранить" || lower == "save" ||
                lower == "стоп" || lower == "stop" ||
                lower == "выход" || lower == "exit" ||
                lower == "помощь" || lower == "help" ||
                lower.StartsWith("/");
        }

        private void SendInput()
        {
            string text = input.Text.Trim();
            if (text.Length == 0) return;
            input.Clear();
            string lower = text.ToLowerInvariant();
            SendCommand(IsEngineCommand(lower) ? text : "чат " + text);
            input.Focus();
        }

        private void OnInputKeyDown(object sender, KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Enter && !e.Shift)
            {
                e.SuppressKeyPress = true;
                SendInput();
            }
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            if (closeAllowed) return;
            if (engine == null)
            {
                closeAllowed = true;
                return;
            }
            try
            {
                if (engine.HasExited)
                {
                    closeAllowed = true;
                    return;
                }
            }
            catch
            {
                closeAllowed = true;
                return;
            }

            e.Cancel = true;
            if (closing) return;
            closing = true;
            SetStatus("●  Сохраняю модель и закрываю...", TextMuted);
            try
            {
                if (engineInput != null)
                {
                    engineInput.WriteLine("выход");
                    engineInput.Flush();
                }
            }
            catch { }

            var waiter = new Thread(delegate()
            {
                try
                {
                    if (!engine.WaitForExit(120000))
                    {
                        try { engine.Kill(); } catch { }
                    }
                }
                catch { }
                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        closeAllowed = true;
                        Close();
                    });
                }
                catch { }
            });
            waiter.IsBackground = true;
            waiter.Start();
        }
    }

    internal static class Program
    {
        [STAThread]
        private static void Main(string[] args)
        {
            bool full = false;
            if (args != null)
            {
                foreach (string arg in args)
                {
                    if (String.Equals(arg, "-full", StringComparison.OrdinalIgnoreCase))
                        full = true;
                }
            }
            if (!full)
            {
                string modeFile = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vertyshka-build-mode.txt");
                try
                {
                    if (File.Exists(modeFile) &&
                        String.Equals(File.ReadAllText(modeFile).Trim(), "FULL", StringComparison.OrdinalIgnoreCase))
                        full = true;
                }
                catch { }
            }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm(full));
        }
    }
}