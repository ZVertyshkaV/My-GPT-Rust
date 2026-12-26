using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace GPTDesktop
{
    public sealed class MainForm : Form
    {
        private TextBox output;
        private TextBox input;
        private Label status;
        private Process engine;
        private StreamWriter engineInput;
        private bool closing = false;
        private bool closeAllowed = false;
        private readonly string baseDir = AppDomain.CurrentDomain.BaseDirectory;

        public MainForm()
        {
            Text = "GPT — локальный помощник";
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(760, 520);
            Size = new Size(980, 700);
            Font = new Font("Segoe UI", 9F);
            BuildLayout();
            Load += delegate { StartEngine(); };
            FormClosing += OnFormClosing;
        }

        private void BuildLayout()
        {
            var root = new TableLayoutPanel();
            root.Dock = DockStyle.Fill;
            root.ColumnCount = 1;
            root.RowCount = 3;
            root.RowStyles.Add(new RowStyle(SizeType.Absolute, 42));
            root.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            root.RowStyles.Add(new RowStyle(SizeType.Absolute, 100));
            Controls.Add(root);

            var top = new Panel();
            top.Dock = DockStyle.Fill;
            status = new Label();
            status.AutoSize = false;
            status.Dock = DockStyle.Fill;
            status.TextAlign = ContentAlignment.MiddleLeft;
            status.Padding = new Padding(12, 0, 0, 0);
            status.Text = "Запуск модели...";
            top.Controls.Add(status);
            root.Controls.Add(top, 0, 0);

            output = new TextBox();
            output.Dock = DockStyle.Fill;
            output.Multiline = true;
            output.ReadOnly = true;
            output.ScrollBars = ScrollBars.Both;
            output.WordWrap = false;
            output.Font = new Font("Consolas", 9F);
            output.BackColor = Color.FromArgb(22, 24, 28);
            output.ForeColor = Color.FromArgb(225, 230, 235);
            output.HideSelection = false;
            root.Controls.Add(output, 0, 1);

            var bottom = new TableLayoutPanel();
            bottom.Dock = DockStyle.Fill;
            bottom.ColumnCount = 1;
            bottom.RowCount = 2;
            bottom.RowStyles.Add(new RowStyle(SizeType.Absolute, 48));
            bottom.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            root.Controls.Add(bottom, 0, 2);

            var commandPanel = new TableLayoutPanel();
            commandPanel.Dock = DockStyle.Fill;
            commandPanel.ColumnCount = 2;
            commandPanel.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            commandPanel.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 110));
            input = new TextBox();
            input.Dock = DockStyle.Fill;
            input.Font = new Font("Segoe UI", 10F);
            input.Margin = new Padding(8, 8, 4, 4);
            input.KeyDown += OnInputKeyDown;
            var send = new Button();
            send.Text = "Отправить";
            send.Dock = DockStyle.Fill;
            send.Margin = new Padding(4, 6, 8, 4);
            send.Click += delegate { SendInput(); };
            commandPanel.Controls.Add(input, 0, 0);
            commandPanel.Controls.Add(send, 1, 0);
            bottom.Controls.Add(commandPanel, 0, 0);

            var buttons = new FlowLayoutPanel();
            buttons.Dock = DockStyle.Fill;
            buttons.FlowDirection = FlowDirection.LeftToRight;
            buttons.WrapContents = true;
            buttons.Padding = new Padding(5, 0, 5, 0);
            AddButton(buttons, "Обучить 500", delegate { SendCommand("обучи 500"); });
            AddButton(buttons, "Переучить 200", delegate { SendCommand("/переучи 200"); });
            AddButton(buttons, "Стоп", delegate { SendCommand("стоп"); });
            AddButton(buttons, "Экспорт GGUF", delegate { SendCommand("экспорт model.gguf"); });
            AddButton(buttons, "Тест русский", delegate { SendCommand("тест русский"); });
            AddButton(buttons, "Статистика", delegate { SendCommand("/статистика"); });
            AddButton(buttons, "Тест", delegate { SendCommand("тест"); });
            AddButton(buttons, "Сохранить", delegate { SendCommand("/сохранить"); });
            AddButton(buttons, "Помощь", delegate { SendCommand("помощь"); });
            AddButton(buttons, "Выход", delegate { Close(); });
            bottom.Controls.Add(buttons, 0, 1);
        }

        private void AddButton(Control parent, string title, EventHandler click)
        {
            var b = new Button();
            b.Text = title;
            b.AutoSize = true;
            b.Height = 30;
            b.Margin = new Padding(3, 3, 3, 3);
            b.Click += click;
            parent.Controls.Add(b);
        }

        private void StartEngine()
        {
            if (engine != null && !engine.HasExited) return;
            string exe = Path.Combine(baseDir, "gpt_cuda.exe");
            if (!File.Exists(exe))
            {
                SetStatus("Не найден gpt_cuda.exe — сначала собери проект через build_desktop.ps1");
                Append("Не найден файл: " + exe + "\r\nСначала запусти build_desktop.ps1 в папке проекта.\r\n");
                return;
            }
            try
            {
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
                engine = new Process();
                engine.StartInfo = psi;
                engine.EnableRaisingEvents = true;
                engine.Exited += delegate { SetStatus("Модель завершила работу."); };
                if (!engine.Start()) throw new Exception("Не удалось запустить gpt_cuda.exe");
                engineInput = new StreamWriter(engine.StandardInput.BaseStream, new UTF8Encoding(false));
                engineInput.AutoFlush = true;
                SetStatus("Модель запущена. Обычный текст отправляется как запрос.");
                StartReader(engine.StandardOutput);
                StartReader(engine.StandardError);
            }
            catch (Exception ex)
            {
                SetStatus("Ошибка запуска модели");
                Append("Ошибка запуска: " + ex.Message + "\r\n");
            }
        }

        private void StartReader(StreamReader reader)
        {
            var thread = new Thread(delegate()
            {
                char[] buffer = new char[2048];
                try
                {
                    int count;
                    while ((count = reader.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        Append(new string(buffer, 0, count));
                    }
                }
                catch (ObjectDisposedException) { }
                catch (Exception ex) { Append("\r\n[поток вывода]: " + ex.Message + "\r\n"); }
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void Append(string text)
        {
            if (IsDisposed || !IsHandleCreated) return;
            try
            {
                BeginInvoke((MethodInvoker)delegate
                {
                    if (IsDisposed) return;
                    output.AppendText(text);
                    if (output.TextLength > 800000)
                    {
                        output.Select(0, 250000);
                        output.SelectedText = "[старый вывод очищен]\r\n";
                    }
                    output.SelectionStart = output.TextLength;
                    output.ScrollToCaret();
                });
            }
            catch { }
        }

        private void SetStatus(string text)
        {
            if (IsDisposed || !IsHandleCreated) return;
            try { BeginInvoke((MethodInvoker)delegate { if (!IsDisposed) status.Text = text; }); }
            catch { }
        }

        private void SendCommand(string command)
        {
            if (engine == null || engine.HasExited)
            {
                Append("Модель не запущена. Проверь gpt_cuda.exe.\r\n");
                return;
            }
            try
            {
                engineInput.WriteLine(command);
                engineInput.Flush();
                Append("\r\n> " + command + "\r\n");
            }
            catch (Exception ex) { Append("Не удалось отправить команду: " + ex.Message + "\r\n"); }
        }

        private void SendInput()
        {
            string text = input.Text.Trim();
            if (text.Length == 0) return;
            input.Clear();
            string lower = text.ToLowerInvariant();
            bool command = lower.StartsWith("обучи ") || lower == "обучи" || lower.StartsWith("обучить") || lower.StartsWith("train") ||
                lower.StartsWith("/переучи") || lower.StartsWith("переучи") || lower.StartsWith("сгенерируй ") || lower.StartsWith("generate ") ||
                lower.StartsWith("запомни ") || lower.StartsWith("не так ") || lower == "тест" || lower.StartsWith("тест ") ||
                lower.StartsWith("экспорт") || lower == "статистика" || lower == "/статистика" ||
                lower == "сохранить" || lower == "/сохранить" || lower == "save" || lower == "стоп" || lower == "stop" ||
                lower == "выход" || lower == "exit" || lower == "помощь" || lower == "help" || lower.StartsWith("/");
            SendCommand(command ? text : "сгенерируй " + text);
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
            if (engine == null || engine.HasExited)
            {
                closeAllowed = true;
                return;
            }
            e.Cancel = true;
            if (closing) return;
            closing = true;
            SetStatus("Останавливаю обучение и сохраняю веса перед выходом...");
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
        private static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm());
        }
    }
}
