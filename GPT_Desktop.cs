using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Globalization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("Vertyshka_AI")]
[assembly: AssemblyProduct("Vertyshka_AI")]
[assembly: AssemblyCompany("Vertyshka_AI")]
[assembly: AssemblyDescription("Локальная языковая модель на Rust и CUDA/cuBLAS")]
[assembly: AssemblyVersion("1.0.2.0")]
[assembly: AssemblyFileVersion("1.0.2.0")]

namespace GPTDesktop
{
    public sealed class MainForm : Form
    {
        private static readonly Color Bg = Color.FromArgb(13, 17, 24);
        private static readonly Color SidebarBg = Color.FromArgb(17, 23, 32);
        private static readonly Color CardBg = Color.FromArgb(23, 31, 43);
        private static readonly Color CardAlt = Color.FromArgb(29, 39, 53);
        private static readonly Color Border = Color.FromArgb(43, 55, 72);
        private static readonly Color Accent = Color.FromArgb(91, 156, 245);
        private static readonly Color TextMain = Color.FromArgb(235, 240, 247);
        private static readonly Color TextMuted = Color.FromArgb(147, 161, 181);
        private static readonly Color Green = Color.FromArgb(93, 196, 139);
        private static readonly Color Red = Color.FromArgb(238, 111, 111);
        private const string ChatBegin = "__VERTYSHKA_CHAT_BEGIN__";
        private const string ChatEnd = "__VERTYSHKA_CHAT_END__";
        private const string EventPrefix = "__VERTYSHKA_EVENT__:";

        private readonly string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        private readonly bool fullMode;
        private readonly bool model100m;

        private string CheckpointName
        {
            get { return model100m ? "brain_v7_100m.bin" : (fullMode ? "brain_v6_full.bin" : "brain_v6.bin"); }
        }
        private readonly List<Button> navigation = new List<Button>();
        private readonly List<Label> fileRows = new List<Label>();
        private readonly StringBuilder pendingAssistant = new StringBuilder();
        private readonly System.Windows.Forms.Timer uiTimer = new System.Windows.Forms.Timer();

        private Panel pageHost;
        private Panel chatPage;
        private Panel trainingPage;
        private Panel diagnosticsPage;
        private Panel filesPage;
        private RichTextBox chatHistory;
        private RichTextBox consoleLog;
        private TextBox chatInput;
        private NumericUpDown rawSteps;
        private NumericUpDown resumeSteps;
        private NumericUpDown sftSteps;
        private TextBox sftFile;
        private ProgressBar trainingProgress;
        private Label trainingInfo;
        private Label engineBadge;
        private Label gpuBadge;
        private Label gpuDetails;
        private Label checkpointInfo;
        private Label pageTitle;
        private Label pageSubtitle;
        private Process engine;
        private StreamWriter engineInput;
        private bool closing;
        private bool closeAllowed;
        private bool capturingAssistant;
        private bool trainingActive;
        private int requestedSteps;
        private long lastGlobalStep;
        private string cachedTokenizerFingerprint;
        private bool tokenizerFingerprintLoaded;
        private readonly Dictionary<string, string> onlineCorpusBackups = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        private readonly List<string> onlineCorpusTargets = new List<string>();
        private string onlineSftTarget;
        private string onlineSftBackup;
        private bool cleanupOnlineRawAfterTrain;
        private bool cleanupOnlineSftAfterTrain;
        private bool onlineSftAfterRaw;
        private bool onlineCleanupRequested;
        private ulong onlineTrainingStartStep;
        private int pendingOnlineSftSteps;
        private string pendingOnlineSftFile;
        private string OnlineLearningStatePath { get { return Path.Combine(baseDir, "online_learning_pending.txt"); } }

        public MainForm(bool full, bool use100m)
        {
            model100m = use100m;
            fullMode = full || use100m;
            Text = "Vertyshka AI 1.0.2" + (model100m ? " · 100M" : (fullMode ? " · 50M" : " · POCKET"));
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(1000, 680);
            Size = new Size(1380, 880);
            BackColor = Bg;
            ForeColor = TextMain;
            Font = new Font("Segoe UI", 9F);
            AutoScaleMode = AutoScaleMode.Dpi;
            BuildLayout();
            Shown += delegate
            {
                LoadOnlineTrainingState();
                AppendChat("Система", "Запускаю локальный Rust-движок. Первый старт может занять несколько секунд.", TextMuted);
                try
                {
                    EnsureEmbeddedFile("VertyshkaVocab", "vocab_v5.txt");
                    EnsureEmbeddedFile("VertyshkaTokens", "tokens_v5.txt");
                    EnsureEmbeddedFile("VertyshkaSftExample", "sft.example.jsonl");
                }
                catch (Exception ex)
                {
                    SetEngineBadge("●  Движок: ошибка ресурсов", Red);
                    AppendConsole("Не удалось подготовить встроенные словари/ресурсы: " + ex.Message, Red);
                    return;
                }
                StartEngine();
                RefreshGpuAsync();
                RefreshFiles();
                uiTimer.Interval = 5000;
                uiTimer.Tick += delegate { RefreshFiles(); UpdateEngineBadge(); };
                uiTimer.Start();
                CheckForApplicationUpdateAsync();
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
            root.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 238));
            root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            Controls.Add(root);

            root.Controls.Add(BuildSidebar(), 0, 0);

            var main = new TableLayoutPanel();
            main.Dock = DockStyle.Fill;
            main.Margin = new Padding(0);
            main.Padding = new Padding(0);
            main.ColumnCount = 1;
            main.RowCount = 2;
            main.RowStyles.Add(new RowStyle(SizeType.Absolute, 92));
            main.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            root.Controls.Add(main, 1, 0);

            main.Controls.Add(BuildHeader(), 0, 0);
            pageHost = new Panel();
            pageHost.Dock = DockStyle.Fill;
            pageHost.BackColor = Bg;
            pageHost.Padding = new Padding(18, 8, 18, 18);
            main.Controls.Add(pageHost, 0, 1);

            chatPage = BuildChatPage();
            trainingPage = BuildTrainingPage();
            diagnosticsPage = BuildDiagnosticsPage();
            filesPage = BuildFilesPage();
            pageHost.Controls.Add(chatPage);
            pageHost.Controls.Add(trainingPage);
            pageHost.Controls.Add(diagnosticsPage);
            pageHost.Controls.Add(filesPage);
            ShowPage("Чат");
        }

        private Control BuildSidebar()
        {
            var side = new Panel();
            side.Dock = DockStyle.Fill;
            side.BackColor = SidebarBg;
            side.Padding = new Padding(16, 20, 16, 16);

            var layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.ColumnCount = 1;
            layout.RowCount = 4;
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 112));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 112));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 48));
            side.Controls.Add(layout);

            var brand = new Panel();
            brand.Dock = DockStyle.Fill;
            var logo = MakeLabel("VERTYSHKA", 23F, FontStyle.Bold, Accent);
            logo.Location = new Point(2, 0);
            logo.AutoSize = true;
            brand.Controls.Add(logo);
            var version = MakeLabel("AI 1.0.2  ·  RUST / CUDA", 8F, FontStyle.Bold, TextMuted);
            version.Location = new Point(5, 43);
            version.AutoSize = true;
            brand.Controls.Add(version);
            var mode = MakeLabel(model100m ? "FULL  ·  100M ПАРАМЕТРОВ" : (fullMode ? "FULL  ·  50M ПАРАМЕТРОВ" : "POCKET  ·  GGUF"), 8F, FontStyle.Bold, Green);
            mode.Location = new Point(5, 68);
            mode.AutoSize = true;
            brand.Controls.Add(mode);
            layout.Controls.Add(brand, 0, 0);

            var statusCard = new Panel();
            statusCard.Dock = DockStyle.Fill;
            statusCard.BackColor = CardBg;
            statusCard.Padding = new Padding(10, 8, 8, 6);
            statusCard.Margin = new Padding(0, 4, 0, 12);
            engineBadge = MakeLabel("●  Движок: запуск", 8.5F, FontStyle.Bold, TextMuted);
            engineBadge.Dock = DockStyle.Top;
            engineBadge.Height = 25;
            gpuBadge = MakeLabel("●  GPU: проверка", 8.5F, FontStyle.Bold, TextMuted);
            gpuBadge.Dock = DockStyle.Top;
            gpuBadge.Height = 25;
            statusCard.Controls.Add(gpuBadge);
            statusCard.Controls.Add(engineBadge);
            layout.Controls.Add(statusCard, 0, 1);

            var nav = new FlowLayoutPanel();
            nav.Dock = DockStyle.Fill;
            nav.FlowDirection = FlowDirection.TopDown;
            nav.WrapContents = false;
            nav.AutoScroll = true;
            nav.BackColor = SidebarBg;
            nav.Padding = new Padding(0, 6, 0, 0);
            layout.Controls.Add(nav, 0, 2);
            AddNav(nav, "Чат", "Диалог с моделью");
            AddNav(nav, "Обучение", "Raw training и SFT");
            AddNav(nav, "Диагностика", "GPU, тесты и журнал");
            AddNav(nav, "Файлы модели", "Checkpoint и данные");

            var footer = MakeLabel("Локальная модель  ·  " + (model100m ? "100M FULL" : (fullMode ? "FULL" : "POCKET")), 8F, FontStyle.Regular, TextMuted);
            footer.Dock = DockStyle.Fill;
            footer.TextAlign = ContentAlignment.MiddleLeft;
            layout.Controls.Add(footer, 0, 3);
            return side;
        }

        private Control BuildHeader()
        {
            var header = new Panel();
            header.Dock = DockStyle.Fill;
            header.BackColor = Bg;
            header.Padding = new Padding(26, 13, 26, 8);

            pageTitle = MakeLabel("Чат", 17F, FontStyle.Bold, TextMain);
            pageTitle.Location = new Point(25, 10);
            pageTitle.AutoSize = true;
            header.Controls.Add(pageTitle);

            pageSubtitle = MakeLabel("Общайся с локальной моделью Vertyshka_AI.", 9F, FontStyle.Regular, TextMuted);
            pageSubtitle.Location = new Point(27, 45);
            pageSubtitle.AutoSize = true;
            header.Controls.Add(pageSubtitle);

            var mode = MakeLabel(model100m ? "100M FULL  ·  CTX 2048" : (fullMode ? "50M FULL  ·  CTX 2048" : "POCKET  ·  CTX 2048"), 8F, FontStyle.Bold, Accent);
            mode.AutoSize = true;
            mode.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            mode.Location = new Point(Width - 360, 20);
            header.Controls.Add(mode);
            header.Resize += delegate
            {
                mode.Left = Math.Max(340, header.ClientSize.Width - mode.Width - 26);
            };
            return header;
        }

        private Panel BuildChatPage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;

            var layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.ColumnCount = 1;
            layout.RowCount = 2;
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 112));
            page.Controls.Add(layout);

            var historyCard = MakeCard();
            historyCard.Dock = DockStyle.Fill;
            historyCard.Padding = new Padding(16);
            chatHistory = new RichTextBox();
            chatHistory.Dock = DockStyle.Fill;
            chatHistory.ReadOnly = true;
            chatHistory.BorderStyle = BorderStyle.None;
            chatHistory.BackColor = CardBg;
            chatHistory.ForeColor = TextMain;
            chatHistory.Font = new Font("Segoe UI", 10F);
            chatHistory.WordWrap = true;
            chatHistory.DetectUrls = true;
            chatHistory.ScrollBars = RichTextBoxScrollBars.Vertical;
            historyCard.Controls.Add(chatHistory);
            layout.Controls.Add(historyCard, 0, 0);

            var composer = MakeCard();
            composer.Dock = DockStyle.Fill;
            composer.Margin = new Padding(0, 12, 0, 0);
            composer.Padding = new Padding(12, 10, 12, 10);
            var row = new TableLayoutPanel();
            row.Dock = DockStyle.Fill;
            row.ColumnCount = 2;
            row.RowCount = 1;
            row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            row.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 132));
            composer.Controls.Add(row);

            chatInput = new TextBox();
            chatInput.Dock = DockStyle.Fill;
            chatInput.Multiline = true;
            chatInput.AcceptsReturn = true;
            chatInput.ScrollBars = ScrollBars.Vertical;
            chatInput.BorderStyle = BorderStyle.FixedSingle;
            chatInput.BackColor = CardAlt;
            chatInput.ForeColor = TextMain;
            chatInput.Font = new Font("Segoe UI", 10F);
            chatInput.Margin = new Padding(0, 0, 10, 0);
            chatInput.KeyDown += OnChatKeyDown;
            row.Controls.Add(chatInput, 0, 0);

            var send = MakeButton("Отправить", Accent, delegate { SendChat(); });
            send.Dock = DockStyle.Fill;
            row.Controls.Add(send, 1, 0);
            layout.Controls.Add(composer, 0, 1);
            return page;
        }

        private Panel BuildTrainingPage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;
            var stack = NewStack();
            page.Controls.Add(stack);

            var summary = MakeCard();
            summary.Height = 112;
            summary.Controls.Add(MakeLabel("Состояние обучения", 12F, FontStyle.Bold, TextMain) );
            var note = MakeLabel("Шаги добавляются к существующей модели. Текущий checkpoint не сбрасывается.", 9F, FontStyle.Regular, TextMuted);
            note.Location = new Point(16, 40);
            note.AutoSize = true;
            summary.Controls.Add(note);
            trainingInfo = MakeLabel("Ожидание запуска.", 9F, FontStyle.Bold, Green);
            trainingInfo.Location = new Point(16, 69);
            trainingInfo.AutoSize = true;
            summary.Controls.Add(trainingInfo);
            trainingProgress = new ProgressBar();
            trainingProgress.Location = new Point(16, 91);
            trainingProgress.Size = new Size(760, 8);
            trainingProgress.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Bottom;
            trainingProgress.Style = ProgressBarStyle.Continuous;
            summary.Controls.Add(trainingProgress);
            stack.Controls.Add(summary);

            var raw = MakeCard();
            raw.Height = 150;
            raw.Controls.Add(MakeLabel("Предобучение на корпусах", 12F, FontStyle.Bold, TextMain));
            var rawNote = MakeLabel("Запускает raw next-token обучение. Значение ниже — количество ДОПОЛНИТЕЛЬНЫХ шагов.", 9F, FontStyle.Regular, TextMuted);
            rawNote.Location = new Point(16, 39);
            rawNote.AutoSize = true;
            raw.Controls.Add(rawNote);
            rawSteps = MakeNumber(50000, 1, 10000000);
            rawSteps.Location = new Point(16, 78);
            rawSteps.Width = 150;
            raw.Controls.Add(rawSteps);
            raw.Controls.Add(MakeLabel("шагов", 9F, FontStyle.Regular, TextMuted).WithLocation(176, 82));
            var startRaw = MakeButton("Начать обучение", Accent, delegate { StartRawTraining(); });
            startRaw.Location = new Point(280, 74);
            startRaw.Size = new Size(190, 42);
            raw.Controls.Add(startRaw);
            stack.Controls.Add(raw);

            var resume = MakeCard();
            resume.Height = 126;
            resume.Controls.Add(MakeLabel("Продолжить обучение", 12F, FontStyle.Bold, TextMain));
            var resumeNote = MakeLabel("Короткая дополнительная сессия на текущем checkpoint.", 9F, FontStyle.Regular, TextMuted);
            resumeNote.Location = new Point(16, 39);
            resumeNote.AutoSize = true;
            resume.Controls.Add(resumeNote);
            resumeSteps = MakeNumber(200, 1, 10000000);
            resumeSteps.Location = new Point(16, 76);
            resumeSteps.Width = 150;
            resume.Controls.Add(resumeSteps);
            resume.Controls.Add(MakeLabel("шагов", 9F, FontStyle.Regular, TextMuted).WithLocation(176, 80));
            var resumeButton = MakeButton("Продолжить", CardAlt, delegate { StartResumeTraining(); });
            resumeButton.Location = new Point(280, 72);
            resumeButton.Size = new Size(190, 42);
            resume.Controls.Add(resumeButton);
            stack.Controls.Add(resume);

            var sft = MakeCard();
            sft.Height = 164;
            sft.Controls.Add(MakeLabel("Диалоговое дообучение (SFT)", 12F, FontStyle.Bold, TextMain));
            var sftNote = MakeLabel("Использует sft.jsonl и автоматически создаёт резервную копию базового checkpoint.", 9F, FontStyle.Regular, TextMuted);
            sftNote.Location = new Point(16, 39);
            sftNote.AutoSize = true;
            sft.Controls.Add(sftNote);
            sftFile = new TextBox();
            sftFile.Text = "sft.jsonl";
            sftFile.Location = new Point(16, 75);
            sftFile.Size = new Size(250, 30);
            sftFile.BackColor = CardAlt;
            sftFile.ForeColor = TextMain;
            sftFile.BorderStyle = BorderStyle.FixedSingle;
            sft.Controls.Add(sftFile);
            sftSteps = MakeNumber(1000, 1, 10000000);
            sftSteps.Location = new Point(280, 75);
            sftSteps.Width = 130;
            sft.Controls.Add(sftSteps);
            var sftButton = MakeButton("Запустить SFT", CardAlt, delegate { StartSftTraining(); });
            sftButton.Location = new Point(435, 70);
            sftButton.Size = new Size(160, 42);
            sft.Controls.Add(sftButton);
            var rollback = MakeButton("Откатить последнее SFT", CardAlt, delegate { ConfirmAndSend("/откат-sft", "Откатить последние веса SFT из резервной копии?"); });
            rollback.Location = new Point(16, 117);
            rollback.Size = new Size(235, 34);
            sft.Controls.Add(rollback);
            stack.Controls.Add(sft);

            var controls = MakeCard();
            controls.Height = 96;
            controls.Controls.Add(MakeLabel("Управление", 12F, FontStyle.Bold, TextMain));
            var stop = MakeButton("Остановить и сохранить", Red, delegate { StopTraining(); });
            stop.Location = new Point(16, 42);
            stop.Size = new Size(220, 38);
            controls.Controls.Add(stop);
            var save = MakeButton("Сохранить веса", CardAlt, delegate { ConfirmAndSend("/сохранить", "Сохранить текущие веса модели?"); });
            save.Location = new Point(250, 42);
            save.Size = new Size(160, 38);
            controls.Controls.Add(save);
            stack.Controls.Add(controls);

            page.Resize += delegate { ResizeStackCards(stack); };
            ResizeStackCards(stack);
            return page;
        }

        private Panel BuildDiagnosticsPage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;
            var toolbar = new FlowLayoutPanel();
            toolbar.Dock = DockStyle.Top;
            toolbar.Height = 58;
            toolbar.WrapContents = false;
            toolbar.AutoScroll = true;
            toolbar.BackColor = Bg;
            toolbar.Controls.Add(MakeButton("Проверить GPU", Accent, delegate { RefreshGpuAsync(); }));
            toolbar.Controls.Add(MakeButton("Все тесты", CardAlt, delegate { SendEngineCommand("тест"); }));
            toolbar.Controls.Add(MakeButton("Тест русского", CardAlt, delegate { SendEngineCommand("тест русский"); }));
            toolbar.Controls.Add(MakeButton("Статистика", CardAlt, delegate { SendEngineCommand("/статистика"); }));
            toolbar.Controls.Add(MakeButton("Помощь", CardAlt, delegate { SendEngineCommand("помощь"); }));
            toolbar.Controls.Add(MakeButton("Обновить приложение → 100M", CardAlt, delegate { StartApplicationUpdate(); }));
            page.Controls.Add(toolbar);

            gpuDetails = MakeLabel("GPU ещё не проверена.", 9F, FontStyle.Regular, TextMuted);
            gpuDetails.Dock = DockStyle.Top;
            gpuDetails.Height = 48;
            page.Controls.Add(gpuDetails);

            var consoleCard = MakeCard();
            consoleCard.Dock = DockStyle.Fill;
            consoleCard.Padding = new Padding(12);
            consoleCard.Margin = new Padding(0, 8, 0, 0);
            consoleLog = new RichTextBox();
            consoleLog.Dock = DockStyle.Fill;
            consoleLog.ReadOnly = true;
            consoleLog.BorderStyle = BorderStyle.None;
            consoleLog.BackColor = CardBg;
            consoleLog.ForeColor = TextMain;
            consoleLog.Font = new Font("Consolas", 9F);
            consoleLog.WordWrap = false;
            consoleLog.ScrollBars = RichTextBoxScrollBars.Both;
            consoleCard.Controls.Add(consoleLog);
            page.Controls.Add(consoleCard);
            consoleCard.BringToFront();
            toolbar.BringToFront();
            gpuDetails.BringToFront();
            return page;
        }

        private Panel BuildFilesPage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;

            var toolbar = new FlowLayoutPanel();
            toolbar.Dock = DockStyle.Top;
            toolbar.Height = 58;
            toolbar.WrapContents = false;
            toolbar.AutoScroll = true;
            toolbar.BackColor = Bg;
            toolbar.Controls.Add(MakeButton("Обновить", Accent, delegate { RefreshFiles(); }));
            toolbar.Controls.Add(MakeButton("Открыть папку проекта", CardAlt, delegate { OpenProjectFolder(); }));
            toolbar.Controls.Add(MakeButton("Создать пример sft.jsonl", CardAlt, delegate { CreateSftTemplate(); }));
            toolbar.Controls.Add(MakeButton("Менеджер checkpoint", CardAlt, delegate { ShowCheckpointManager(); }));
            toolbar.Controls.Add(MakeButton("Экспорт GGUF", CardAlt, delegate { ExportGguf(); }));
            toolbar.Controls.Add(MakeButton("Инструменты проекта", CardAlt, delegate { StartProjectManager(); }));
            toolbar.Controls.Add(MakeButton("Интернет / датасеты", Accent, delegate { OpenOnlineLearning(); }));
            page.Controls.Add(toolbar);

            var card = MakeCard();
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(18);
            card.Margin = new Padding(0, 8, 0, 0);
            var heading = MakeLabel("Файлы модели и данных", 13F, FontStyle.Bold, TextMain);
            heading.Location = new Point(18, 14);
            heading.AutoSize = true;
            card.Controls.Add(heading);
            var info = MakeLabel("Файлы для проверки. Онлайн-менеджер сохраняет резервные копии корпусов и не изменяет checkpoint напрямую.", 9F, FontStyle.Regular, TextMuted);
            info.Location = new Point(18, 44);
            info.AutoSize = true;
            card.Controls.Add(info);

            string brain = CheckpointName;
            AddFileRow(card, "Checkpoint", brain, 88);
            AddFileRow(card, "Русский корпус", "rus_corpus.txt", 132);
            AddFileRow(card, "Rust-корпус", "rust_corpus.txt", 176);
            AddFileRow(card, "Токены", "tokens_v5.txt", 220);
            AddFileRow(card, "Словарь", "vocab_v5.txt", 264);
            AddFileRow(card, "SFT-датасет", "sft.jsonl", 308);
            AddFileRow(card, "Память", "memory.txt", 352);
            checkpointInfo = MakeLabel("Checkpoint будет показан здесь.", 9F, FontStyle.Bold, Green);
            checkpointInfo.Location = new Point(18, 410);
            checkpointInfo.AutoSize = true;
            card.Controls.Add(checkpointInfo);
            page.Controls.Add(card);
            toolbar.BringToFront();
            return page;
        }

        private void OpenOnlineLearning()
        {
            if (onlineCorpusTargets.Count > 0 || !String.IsNullOrEmpty(onlineSftTarget))
            {
                MessageBox.Show("Уже есть ожидающие онлайн-данные. Сначала используй их в обучении или вручную разберись с файлами и резервными копиями. Новая загрузка пока заблокирована, чтобы не потерять связь с предыдущими данными.",
                    "Ожидающие данные", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (trainingActive)
            {
                MessageBox.Show("Нельзя менять обучающие корпуса во время активной тренировки. Сначала останови обучение и дождись сохранения checkpoint.",
                    "Интернет-обучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            using (OnlineLearningForm form = new OnlineLearningForm(baseDir))
            {
                if (form.ShowDialog(this) != DialogResult.OK) return;

                onlineCorpusBackups.Clear();
                onlineCorpusTargets.Clear();
                foreach (string target in form.CorpusTargetPaths)
                    onlineCorpusTargets.Add(target);
                foreach (KeyValuePair<string, string> pair in form.CorpusBackupPaths)
                    onlineCorpusBackups[pair.Key] = pair.Value;

                onlineSftTarget = form.ProducedSft ? form.SftTargetPath : null;
                onlineSftBackup = form.ProducedSft ? form.SftBackupPath : null;
                onlineCleanupRequested = form.CleanupAfterTraining;
                if (form.ProducedSft && sftFile != null) sftFile.Text = form.SftFileName;
                PersistOnlineTrainingState();
                RefreshFiles();

                bool startRaw = form.AutoStartRaw &&
                    File.Exists(Path.Combine(baseDir, "rus_corpus.txt")) &&
                    File.Exists(Path.Combine(baseDir, "rust_corpus.txt"));
                bool startSft = form.AutoStartSft && !String.IsNullOrEmpty(onlineSftTarget) &&
                    File.Exists(onlineSftTarget);

                if (form.AutoStartRaw && !startRaw)
                    AppendConsole("Автозапуск raw пропущен: нужны оба файла rus_corpus.txt и rust_corpus.txt. Загруженные файлы оставлены на диске.", Red);

                if (startRaw)
                {
                    cleanupOnlineRawAfterTrain = form.CleanupAfterTraining;
                    onlineSftAfterRaw = startSft;
                    if (startSft)
                    {
                        cleanupOnlineSftAfterTrain = form.CleanupAfterTraining;
                        pendingOnlineSftSteps = form.SftTrainingSteps;
                        pendingOnlineSftFile = form.SftFileName;
                    }
                    StartOnlineRawTraining(form.RawTrainingSteps);
                }
                else if (startSft)
                {
                    // A standalone SFT run does not consume newly downloaded raw corpora.
                    cleanupOnlineRawAfterTrain = false;
                    cleanupOnlineSftAfterTrain = form.CleanupAfterTraining;
                    StartOnlineSftTraining(form.SftFileName, form.SftTrainingSteps);
                }
                else
                {
                    onlineSftAfterRaw = false;
                    AppendConsole("Данные подготовлены. Запусти raw pretraining или SFT на вкладке «Обучение». После успешного шага checkpoint временные данные будут очищены согласно настройке.", Green);
                }
            }
        }

        private void StartOnlineRawTraining(int steps)
        {
            if (trainingActive) return;
            requestedSteps = steps;
            trainingProgress.Value = 0;
            trainingInfo.Text = "Онлайн-данные готовы. Запуск raw pretraining...";
            onlineTrainingStartStep = GetCurrentCheckpointStep();
            if (SendEngineCommand("обучи " + steps.ToString()))
            {
                trainingActive = true;
                AppendConsole("Онлайн-pretraining запущен. Временные корпуса будут очищены после TRAIN_END, старые файлы восстановятся.", Green);
            }
            else
            {
                SetTrainingInfo("Не удалось запустить raw pretraining. Загруженные файлы сохранены.", Red);
                cleanupOnlineRawAfterTrain = false;
                cleanupOnlineSftAfterTrain = false;
                onlineSftAfterRaw = false;
                pendingOnlineSftFile = null;
                pendingOnlineSftSteps = 0;
            }
        }

        private void StartOnlineSftTraining(string file, int steps)
        {
            if (trainingActive) return;
            if (String.IsNullOrEmpty(file) || file.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ||
                !File.Exists(Path.Combine(baseDir, file)))
            {
                SetTrainingInfo("Онлайн SFT-файл не найден. Файл оставлен без удаления.", Red);
                cleanupOnlineSftAfterTrain = false;
                return;
            }
            requestedSteps = steps;
            trainingProgress.Value = 0;
            trainingInfo.Text = "Запуск assistant-only SFT на загруженных диалогах...";
            onlineTrainingStartStep = GetCurrentCheckpointStep();
            if (SendEngineCommand("sft " + file + " " + steps.ToString()))
            {
                trainingActive = true;
                AppendConsole("Онлайн SFT запущен на " + file + ".", Green);
            }
            else
            {
                SetTrainingInfo("Не удалось запустить онлайн SFT. Датасет сохранён.", Red);
                cleanupOnlineRawAfterTrain = false;
                cleanupOnlineSftAfterTrain = false;
                onlineSftAfterRaw = false;
            }
        }

        private ulong GetCurrentCheckpointStep()
        {
            string path = Path.Combine(baseDir, CheckpointName);
            try
            {
                using (FileStream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                using (StreamReader reader = new StreamReader(stream, Encoding.ASCII))
                {
                    string header = reader.ReadLine();
                    if (String.IsNullOrEmpty(header)) return 0;
                    string[] parts = header.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                    ulong step;
                    if (parts.Length < 4 || !UInt64.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out step))
                        return 0;
                    return step;
                }
            }
            catch { return 0; }
        }

        private void RestoreOnlineFile(string target, string backup)
        {
            if (String.IsNullOrEmpty(target)) return;
            try
            {
                if (!String.IsNullOrEmpty(backup) && !File.Exists(backup))
                    throw new FileNotFoundException("Резервная копия отсутствует; исходный/онлайн-файл оставлен без удаления.", backup);
                string targetName = Path.GetFileName(target);
                if (String.Equals(targetName, "rus_corpus.txt", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(targetName, "rust_corpus.txt", StringComparison.OrdinalIgnoreCase))
                {
                    string tokenCache = target + ".tok";
                    if (File.Exists(tokenCache)) File.Delete(tokenCache);
                }
                if (File.Exists(target)) File.Delete(target);
                if (!String.IsNullOrEmpty(backup)) File.Move(backup, target);
                AppendConsole("Временные обучающие данные и производный token cache очищены: " + Path.GetFileName(target) +
                    (String.IsNullOrEmpty(backup) ? "" : "; исходный файл восстановлен."), TextMuted);
            }
            catch (Exception ex)
            {
                AppendConsole("Не удалось очистить онлайн-файл " + Path.GetFileName(target) + ": " + ex.Message +
                    ". Файл и резервная копия сохранены для ручного восстановления.", Red);
            }
        }

        private void CleanupOnlineCorpora()
        {
            foreach (string target in onlineCorpusTargets)
            {
                string backup;
                onlineCorpusBackups.TryGetValue(target, out backup);
                RestoreOnlineFile(target, backup);
            }
            onlineCorpusTargets.Clear();
            onlineCorpusBackups.Clear();
            cleanupOnlineRawAfterTrain = false;
            PersistOnlineTrainingState();
            RefreshFiles();
        }

        private void CleanupOnlineSft()
        {
            RestoreOnlineFile(onlineSftTarget, onlineSftBackup);
            onlineSftTarget = null;
            onlineSftBackup = null;
            cleanupOnlineSftAfterTrain = false;
            PersistOnlineTrainingState();
            RefreshFiles();
        }

        private string EncodeStatePath(string value)
        {
            return String.IsNullOrEmpty(value) ? "" : Convert.ToBase64String(Encoding.UTF8.GetBytes(value));
        }

        private string DecodeStatePath(string value)
        {
            return String.IsNullOrEmpty(value) ? "" : Encoding.UTF8.GetString(Convert.FromBase64String(value));
        }

        private void PersistOnlineTrainingState()
        {
            try
            {
                if (!onlineCleanupRequested || (onlineCorpusTargets.Count == 0 && String.IsNullOrEmpty(onlineSftTarget)))
                {
                    if (File.Exists(OnlineLearningStatePath)) File.Delete(OnlineLearningStatePath);
                    return;
                }
                var lines = new List<string>();
                lines.Add("VERTYSHKA_ONLINE_STATE_V1");
                lines.Add("CLEANUP\t1");
                foreach (string target in onlineCorpusTargets)
                {
                    string backup;
                    onlineCorpusBackups.TryGetValue(target, out backup);
                    lines.Add("RAW\t" + EncodeStatePath(target) + "\t" + EncodeStatePath(backup));
                }
                if (!String.IsNullOrEmpty(onlineSftTarget))
                    lines.Add("SFT\t" + EncodeStatePath(onlineSftTarget) + "\t" + EncodeStatePath(onlineSftBackup));
                string temp = OnlineLearningStatePath + ".tmp";
                File.WriteAllLines(temp, lines.ToArray(), new UTF8Encoding(false));
                if (File.Exists(OnlineLearningStatePath)) File.Delete(OnlineLearningStatePath);
                File.Move(temp, OnlineLearningStatePath);
            }
            catch (Exception ex)
            {
                AppendConsole("Не удалось сохранить состояние онлайн-очистки: " + ex.Message +
                    ". Загруженные данные не удаляются автоматически после перезапуска.", Red);
            }
        }

        private void LoadOnlineTrainingState()
        {
            if (!File.Exists(OnlineLearningStatePath)) return;
            try
            {
                string[] lines = File.ReadAllLines(OnlineLearningStatePath, Encoding.UTF8);
                if (lines.Length == 0 || lines[0] != "VERTYSHKA_ONLINE_STATE_V1")
                    throw new InvalidDataException("неизвестный формат файла");
                onlineCorpusTargets.Clear();
                onlineCorpusBackups.Clear();
                onlineSftTarget = null;
                onlineSftBackup = null;
                onlineCleanupRequested = false;
                foreach (string line in lines)
                {
                    string[] parts = line.Split('\t');
                    if (parts.Length < 2) continue;
                    if (parts[0] == "CLEANUP" && parts[1] == "1")
                        onlineCleanupRequested = true;
                    else if ((parts[0] == "RAW" || parts[0] == "SFT") && parts.Length >= 3)
                    {
                        string target = DecodeStatePath(parts[1]);
                        string backup = DecodeStatePath(parts[2]);
                        if (String.IsNullOrEmpty(target)) continue;
                        string fullTarget = Path.GetFullPath(target);
                        string appDirectory = Path.GetFullPath(baseDir).TrimEnd(Path.DirectorySeparatorChar);
                        string targetName = Path.GetFileName(fullTarget);
                        string targetDirectory = Path.GetDirectoryName(fullTarget);
                        bool allowedName = String.Equals(targetName, "rus_corpus.txt", StringComparison.OrdinalIgnoreCase) ||
                            String.Equals(targetName, "rust_corpus.txt", StringComparison.OrdinalIgnoreCase) ||
                            String.Equals(targetName, "sft_online.jsonl", StringComparison.OrdinalIgnoreCase);
                        if (!allowedName || !String.Equals(targetDirectory, appDirectory, StringComparison.OrdinalIgnoreCase))
                            throw new InvalidDataException("путь онлайн-данных находится вне разрешённых файлов папки приложения");
                        if (!String.IsNullOrEmpty(backup))
                        {
                            string fullBackup = Path.GetFullPath(backup);
                            string backupNamePrefix = targetName + ".online-backup-";
                            if (!String.Equals(Path.GetDirectoryName(fullBackup), appDirectory, StringComparison.OrdinalIgnoreCase) ||
                                !Path.GetFileName(fullBackup).StartsWith(backupNamePrefix, StringComparison.OrdinalIgnoreCase))
                                throw new InvalidDataException("путь резервной копии не соответствует шаблону online-backup");
                        }
                        if (parts[0] == "RAW")
                        {
                            onlineCorpusTargets.Add(target);
                            onlineCorpusBackups[target] = backup;
                        }
                        else
                        {
                            onlineSftTarget = target;
                            onlineSftBackup = backup;
                        }
                    }
                }
                if (onlineSftTarget != null && sftFile != null)
                    sftFile.Text = Path.GetFileName(onlineSftTarget);
                if (onlineCleanupRequested && (onlineCorpusTargets.Count > 0 || !String.IsNullOrEmpty(onlineSftTarget)))
                    AppendConsole("Восстановлено состояние онлайн-данных: " + onlineCorpusTargets.Count.ToString() +
                        " raw-файлов" + (String.IsNullOrEmpty(onlineSftTarget) ? "" : " и SFT JSONL") +
                        ". Они будут очищены и заменены прежними файлами только после успешного обучения.", Color.FromArgb(226, 179, 111));
                else
                {
                    AppendConsole("Файл состояния онлайн-очистки не содержит ожидающих данных; удаляю его.", TextMuted);
                    if (File.Exists(OnlineLearningStatePath)) File.Delete(OnlineLearningStatePath);
                }
            }
            catch (Exception ex)
            {
                onlineCorpusTargets.Clear();
                onlineCorpusBackups.Clear();
                onlineSftTarget = null;
                onlineSftBackup = null;
                onlineCleanupRequested = false;
                AppendConsole("Не удалось прочитать состояние онлайн-очистки: " + ex.Message +
                    ". Ничего не удаляю; проверь online_learning_pending.txt вручную.", Red);
            }
        }

        private long ExpectedCheckpointParameters()
        {
            if (model100m) return 99605184L;
            if (fullMode) return 50342784L;
            return 49163136L;
        }

        private string ExpectedCheckpointVersion()
        {
            if (model100m) return "v7f100";
            if (fullMode) return "v6f";
            return "v6p";
        }

        private bool TryHashFileFNV1a(string path, out ulong hash)
        {
            hash = 0xcbf29ce484222325UL;
            if (!File.Exists(path)) return false;
            try
            {
                using (FileStream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
                {
                    byte[] buffer = new byte[8192];
                    int read;
                    while ((read = stream.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        unchecked
                        {
                            for (int i = 0; i < read; i++)
                            {
                                hash ^= buffer[i];
                                hash *= 0x100000001b3UL;
                            }
                        }
                    }
                }
                return true;
            }
            catch { return false; }
        }

        private string GetTokenizerFingerprint()
        {
            if (tokenizerFingerprintLoaded) return cachedTokenizerFingerprint;
            tokenizerFingerprintLoaded = true;
            ulong merges;
            ulong tokens;
            if (!TryHashFileFNV1a(Path.Combine(baseDir, "vocab_v5.txt"), out merges) ||
                !TryHashFileFNV1a(Path.Combine(baseDir, "tokens_v5.txt"), out tokens))
            {
                cachedTokenizerFingerprint = null;
                return null;
            }
            cachedTokenizerFingerprint = "morphbpe-v2:" + merges.ToString("x16", CultureInfo.InvariantCulture) +
                "-" + tokens.ToString("x16", CultureInfo.InvariantCulture);
            return cachedTokenizerFingerprint;
        }

        private string InspectCheckpoint(string path, out bool compatible)
        {
            compatible = false;
            try
            {
                using (FileStream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
                {
                    StringBuilder header = new StringBuilder();
                    bool newline = false;
                    int value;
                    while ((value = stream.ReadByte()) >= 0)
                    {
                        if (value == 10) { newline = true; break; }
                        if (header.Length >= 512) return "Некорректный заголовок";
                        header.Append((char)value);
                    }
                    if (!newline) return "Нет конца заголовка";
                    string[] parts = header.ToString().Trim('\r').Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length != 4 && parts.Length != 5) return "Неизвестный формат заголовка";

                    long parameterCount;
                    ulong step;
                    float loss;
                    if (!Int64.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out parameterCount) ||
                        !UInt64.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out step) ||
                        !Single.TryParse(parts[3], NumberStyles.Float, CultureInfo.InvariantCulture, out loss) ||
                        Single.IsNaN(loss) || Single.IsInfinity(loss) || parameterCount < 1 ||
                        parameterCount > (Int64.MaxValue / 12))
                        return "Некорректные поля заголовка";

                    long expectedBody = parameterCount * 12L;
                    long actualBody = stream.Length - stream.Position;
                    if (actualBody != expectedBody) return "Размер тела не совпадает с заголовком";
                    if (!String.Equals(parts[0], ExpectedCheckpointVersion(), StringComparison.Ordinal) ||
                        parameterCount != ExpectedCheckpointParameters())
                        return String.Format(CultureInfo.InvariantCulture, "Другой профиль: {0}, {1:N0} параметров", parts[0], parameterCount);

                    if (parts.Length == 5)
                    {
                        string currentFingerprint = GetTokenizerFingerprint();
                        if (String.IsNullOrEmpty(currentFingerprint)) return "Не найден словарь для проверки fingerprint";
                        if (!String.Equals(parts[4], currentFingerprint, StringComparison.Ordinal))
                            return "Другой tokenizer fingerprint";
                        compatible = true;
                        return String.Format(CultureInfo.InvariantCulture, "Совместим · шаг {0:N0} · loss {1:0.0000}", step, loss);
                    }

                    // Старые файлы без fingerprint всё ещё принимаются движком, но он выдаёт предупреждение.
                    compatible = true;
                    return String.Format(CultureInfo.InvariantCulture, "Legacy без fingerprint · шаг {0:N0} · loss {1:0.0000}", step, loss);
                }
            }
            catch (Exception ex)
            {
                return "Ошибка чтения: " + ex.Message;
            }
        }

        private void RefreshCheckpointList(ListView list, Label status)
        {
            if (list == null || list.IsDisposed) return;
            list.BeginUpdate();
            list.Items.Clear();
            int found = 0;
            try
            {
                string[] files = Directory.GetFiles(baseDir, "brain*", SearchOption.TopDirectoryOnly);
                Array.Sort(files, StringComparer.OrdinalIgnoreCase);
                foreach (string file in files)
                {
                    string name = Path.GetFileName(file);
                    bool isCandidate = name.EndsWith(".bin", StringComparison.OrdinalIgnoreCase) ||
                        Regex.IsMatch(name, @"^brain\.old[0-9]*$", RegexOptions.IgnoreCase) ||
                        name.IndexOf(".restore_backup_", StringComparison.OrdinalIgnoreCase) >= 0;
                    if (!isCandidate) continue;
                    FileInfo info = new FileInfo(file);
                    bool compatible;
                    string check = InspectCheckpoint(file, out compatible);
                    ListViewItem item = new ListViewItem(name);
                    item.SubItems.Add(FormatBytes(info.Length));
                    item.SubItems.Add(info.LastWriteTime.ToString("yyyy-MM-dd HH:mm"));
                    item.SubItems.Add(String.Equals(name, CheckpointName, StringComparison.OrdinalIgnoreCase) ? "АКТИВНЫЙ · " + check : check);
                    item.Tag = file;
                    if (compatible) item.ForeColor = Green;
                    else item.ForeColor = Red;
                    list.Items.Add(item);
                    found++;
                }
            }
            catch (Exception ex)
            {
                status.Text = "Ошибка чтения checkpoint: " + ex.Message;
            }
            finally { list.EndUpdate(); }
            if (found == 0) status.Text = "Checkpoint-файлы brain* не найдены в папке приложения.";
            else status.Text = "Найдено файлов: " + found.ToString() + ". Совместимость проверяется по версии, числу параметров, размеру и tokenizer fingerprint.";
        }

        private string SelectedCheckpointPath(ListView list)
        {
            if (list.SelectedItems.Count == 0) return null;
            return list.SelectedItems[0].Tag as string;
        }

        private void CreateCheckpointBackup(ListView list, Label status)
        {
            string source = SelectedCheckpointPath(list);
            if (String.IsNullOrEmpty(source))
            {
                MessageBox.Show("Сначала выбери checkpoint в списке.", "Резервная копия", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            try
            {
                FileInfo info = new FileInfo(source);
                string root = Path.GetPathRoot(baseDir);
                DriveInfo drive = new DriveInfo(root);
                if (drive.IsReady && drive.AvailableFreeSpace < info.Length + 64L * 1024L * 1024L)
                {
                    MessageBox.Show("На диске недостаточно свободного места для полной копии checkpoint.", "Резервная копия", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                string stem = Path.GetFileNameWithoutExtension(source);
                string backupName = stem + ".manual_backup_" + DateTime.Now.ToString("yyyyMMdd-HHmmss-fff", CultureInfo.InvariantCulture) + ".bin";
                string destination = Path.Combine(baseDir, backupName);
                File.Copy(source, destination, false);
                if (new FileInfo(destination).Length != info.Length)
                {
                    try { File.Delete(destination); } catch { }
                    throw new IOException("Размер созданной резервной копии не совпадает с оригиналом.");
                }
                status.Text = "Создана копия: " + backupName;
                RefreshCheckpointList(list, status);
                MessageBox.Show("Резервная копия создана без изменения исходного файла:\n" + destination, "Резервная копия", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось создать резервную копию: " + ex.Message, "Резервная копия", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void RestoreSelectedCheckpoint(ListView list, Label status)
        {
            if (trainingActive)
            {
                MessageBox.Show("Нельзя менять checkpoint во время обучения. Сначала останови обучение и дождись сохранения.", "Восстановление", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string source = SelectedCheckpointPath(list);
            if (String.IsNullOrEmpty(source))
            {
                MessageBox.Show("Сначала выбери checkpoint в списке.", "Восстановление", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            string name = Path.GetFileName(source);
            if (String.Equals(name, CheckpointName, StringComparison.OrdinalIgnoreCase))
            {
                MessageBox.Show("Этот файл уже является активным checkpoint.", "Восстановление", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            bool compatible;
            string detail = InspectCheckpoint(source, out compatible);
            if (!compatible)
            {
                MessageBox.Show("Этот файл нельзя восстановить в текущий профиль.\n\n" + detail, "Восстановление", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            DialogResult answer = MessageBox.Show(
                "Загрузить выбранные веса в активную модель?\n\n" + name + "\n" + detail +
                "\n\nПеред заменой движок автоматически сохранит текущий checkpoint как .restore_backup_N. Исходный файл останется на месте.",
                "Подтверждение восстановления",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Warning
            );
            if (answer != DialogResult.Yes) return;
            if (SendEngineCommand("восстанови " + name))
                status.Text = "Команда восстановления отправлена. Результат и резервная копия появятся в журнале движка.";
        }

        private void ShowCheckpointManager()
        {
            var form = new Form();
            form.Text = "Vertyshka_AI — менеджер checkpoint";
            form.StartPosition = FormStartPosition.CenterParent;
            form.Size = new Size(1000, 560);
            form.MinimumSize = new Size(820, 420);
            form.BackColor = Bg;
            form.ForeColor = TextMain;
            form.Font = new Font("Segoe UI", 9F);

            var layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.Padding = new Padding(12);
            layout.ColumnCount = 1;
            layout.RowCount = 3;
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 44));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 68));
            form.Controls.Add(layout);

            var intro = MakeLabel("Checkpoint, SFT backups и ручные копии. Восстановление проверяет архитектуру и tokenizer fingerprint.", 9F, FontStyle.Regular, TextMuted);
            intro.Dock = DockStyle.Fill;
            layout.Controls.Add(intro, 0, 0);

            var list = new ListView();
            list.Dock = DockStyle.Fill;
            list.View = View.Details;
            list.FullRowSelect = true;
            list.GridLines = true;
            list.MultiSelect = false;
            list.HideSelection = false;
            list.BackColor = CardBg;
            list.ForeColor = TextMain;
            list.Columns.Add("Файл", 330);
            list.Columns.Add("Размер", 100);
            list.Columns.Add("Изменён", 140);
            list.Columns.Add("Проверка", 360);
            layout.Controls.Add(list, 0, 1);

            var bottom = new TableLayoutPanel();
            bottom.Dock = DockStyle.Fill;
            bottom.ColumnCount = 1;
            bottom.RowCount = 2;
            bottom.RowStyles.Add(new RowStyle(SizeType.Absolute, 34));
            bottom.RowStyles.Add(new RowStyle(SizeType.Absolute, 34));
            layout.Controls.Add(bottom, 0, 2);

            var status = MakeLabel("Проверка checkpoint...", 9F, FontStyle.Regular, TextMuted);
            status.Dock = DockStyle.Fill;
            bottom.Controls.Add(status, 0, 0);

            var actions = new FlowLayoutPanel();
            actions.Dock = DockStyle.Fill;
            actions.WrapContents = false;
            var refresh = MakeButton("Обновить список", Accent, delegate { RefreshCheckpointList(list, status); });
            var backup = MakeButton("Создать резервную копию", CardAlt, delegate { CreateCheckpointBackup(list, status); });
            var restore = MakeButton("Восстановить выбранный", Red, delegate { RestoreSelectedCheckpoint(list, status); });
            actions.Controls.Add(refresh);
            actions.Controls.Add(backup);
            actions.Controls.Add(restore);
            bottom.Controls.Add(actions, 0, 1);

            RefreshCheckpointList(list, status);
            form.ShowDialog(this);
        }

        private void ExportGguf()
        {
            if (!File.Exists(Path.Combine(baseDir, CheckpointName)))
            {
                MessageBox.Show("Checkpoint текущего профиля не найден. Сначала импортируй или обучи модель.", "Экспорт GGUF", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            using (SaveFileDialog dialog = new SaveFileDialog())
            {
                dialog.Title = "Экспорт Vertyshka_AI в GGUF";
                dialog.Filter = "GGUF model (*.gguf)|*.gguf";
                dialog.DefaultExt = "gguf";
                dialog.AddExtension = true;
                dialog.OverwritePrompt = true;
                dialog.FileName = model100m ? "Vertyshka_AI-100M-FULL.gguf" : (fullMode ? "Vertyshka_AI-FULL-50M.gguf" : "Vertyshka_AI-POCKET-50M.gguf");
                dialog.InitialDirectory = baseDir;
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                if (SendEngineCommand("экспорт " + dialog.FileName))
                {
                    AppendConsole("Экспорт GGUF запущен. Дождись строки GGUF_EXPORT_DONE в журнале.", TextMuted);
                    if (fullMode)
                        AppendConsole("FULL экспортирует полную архитектуру Vertyshka. Для запуска этого custom GGUF в llama.cpp/LM Studio потребуется backend с поддержкой architecture=vertyshka; POCKET остаётся Qwen3-compatible.", Color.FromArgb(226, 179, 111));
                }
            }
        }

        private void AddFileRow(Control parent, string title, string file, int top)
        {
            var label = MakeLabel(title + ": проверка...", 9F, FontStyle.Regular, TextMuted);
            label.Location = new Point(20, top);
            label.AutoSize = true;
            parent.Controls.Add(label);
            fileRows.Add(label);
        }

        private void AddNav(Control parent, string title, string subtitle)
        {
            var button = new Button();
            button.Text = title + Environment.NewLine + subtitle;
            button.TextAlign = ContentAlignment.MiddleLeft;
            button.Padding = new Padding(12, 0, 4, 0);
            button.Width = 196;
            button.Height = 58;
            button.Margin = new Padding(0, 4, 0, 4);
            button.Font = new Font("Segoe UI", 9F, FontStyle.Bold);
            button.ForeColor = TextMain;
            button.BackColor = CardBg;
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderSize = 1;
            button.FlatAppearance.BorderColor = Border;
            button.FlatAppearance.MouseOverBackColor = CardAlt;
            button.Cursor = Cursors.Hand;
            button.Click += delegate { ShowPage(title); };
            navigation.Add(button);
            parent.Controls.Add(button);
        }

        private void ShowPage(string title)
        {
            chatPage.Visible = title == "Чат";
            trainingPage.Visible = title == "Обучение";
            diagnosticsPage.Visible = title == "Диагностика";
            filesPage.Visible = title == "Файлы модели";
            chatPage.BringToFront();
            if (title == "Обучение") trainingPage.BringToFront();
            if (title == "Диагностика") diagnosticsPage.BringToFront();
            if (title == "Файлы модели") filesPage.BringToFront();
            pageTitle.Text = title;
            pageSubtitle.Text =
                title == "Чат" ? "Общайся с локальной моделью Vertyshka_AI." :
                title == "Обучение" ? "Raw pretraining, продолжение и диалоговое SFT." :
                title == "Диагностика" ? "Проверка GPU, тесты Rust-движка и технический журнал." :
                "Состояние checkpoint, словарей и учебных корпусов.";
            foreach (Button button in navigation)
            {
                bool selected = button.Text.StartsWith(title, StringComparison.Ordinal);
                button.BackColor = selected ? Color.FromArgb(36, 57, 82) : CardBg;
                button.FlatAppearance.BorderColor = selected ? Accent : Border;
            }
            if (title == "Файлы модели") RefreshFiles();
            if (title == "Диагностика") RefreshGpuAsync();
        }

        private FlowLayoutPanel NewStack()
        {
            var stack = new FlowLayoutPanel();
            stack.Dock = DockStyle.Fill;
            stack.FlowDirection = FlowDirection.TopDown;
            stack.WrapContents = false;
            stack.AutoScroll = true;
            stack.Padding = new Padding(0, 0, 6, 12);
            stack.BackColor = Bg;
            return stack;
        }

        private void ResizeStackCards(FlowLayoutPanel stack)
        {
            int width = Math.Max(520, stack.ClientSize.Width - 28);
            foreach (Control control in stack.Controls) control.Width = width;
        }

        private Panel MakeCard()
        {
            var panel = new Panel();
            panel.BackColor = CardBg;
            panel.Padding = new Padding(16);
            panel.Margin = new Padding(0, 0, 0, 12);
            return panel;
        }

        private Label MakeLabel(string text, float size, FontStyle style, Color color)
        {
            var label = new Label();
            label.Text = text;
            label.Font = new Font("Segoe UI", size, style);
            label.ForeColor = color;
            label.BackColor = Color.Transparent;
            return label;
        }

        private Button MakeButton(string text, Color background, EventHandler click)
        {
            var button = new Button();
            button.Text = text;
            button.AutoSize = true;
            button.Height = 38;
            button.Margin = new Padding(0, 0, 8, 6);
            button.Padding = new Padding(12, 0, 12, 0);
            button.Font = new Font("Segoe UI", 9F, FontStyle.Bold);
            button.ForeColor = TextMain;
            button.BackColor = background;
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderSize = 1;
            button.FlatAppearance.BorderColor = Border;
            button.FlatAppearance.MouseOverBackColor = Color.FromArgb(46, 65, 88);
            button.Cursor = Cursors.Hand;
            button.Click += click;
            return button;
        }

        private NumericUpDown MakeNumber(int value, int min, int max)
        {
            var number = new NumericUpDown();
            number.Minimum = min;
            number.Maximum = max;
            number.Value = value;
            number.Font = new Font("Segoe UI", 10F);
            number.BackColor = CardAlt;
            number.ForeColor = TextMain;
            number.BorderStyle = BorderStyle.FixedSingle;
            number.ThousandsSeparator = true;
            return number;
        }

        private void StartRawTraining()
        {
            int steps = Decimal.ToInt32(rawSteps.Value);
            if (MessageBox.Show(
                "Запустить raw-обучение на " + steps.ToString("N0") + " дополнительных шагов?\r\n\r\nСуществующий checkpoint будет загружен и продолжен. Сброса весов не будет. Сохранение выполняется периодически.",
                "Предобучение Vertyshka_AI", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;
            requestedSteps = steps;
            trainingActive = false;
            trainingProgress.Value = 0;
            trainingInfo.Text = "Подготовка корпуса и запуск обучения...";
            cleanupOnlineRawAfterTrain = onlineCleanupRequested && onlineCorpusTargets.Count > 0;
            onlineTrainingStartStep = GetCurrentCheckpointStep();
            if (SendEngineCommand("обучи " + steps.ToString())) trainingActive = true;
            else
            {
                cleanupOnlineRawAfterTrain = false;
                SetTrainingInfo("Команда не отправлена. Проверь запуск движка.", Red);
            }
        }

        private void StartResumeTraining()
        {
            int steps = Decimal.ToInt32(resumeSteps.Value);
            if (MessageBox.Show("Добавить ещё " + steps.ToString("N0") + " шагов к текущему checkpoint?", "Продолжить обучение", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
            requestedSteps = steps;
            trainingActive = false;
            trainingProgress.Value = 0;
            trainingInfo.Text = "Подготовка продолжения обучения...";
            cleanupOnlineRawAfterTrain = onlineCleanupRequested && onlineCorpusTargets.Count > 0;
            onlineTrainingStartStep = GetCurrentCheckpointStep();
            if (SendEngineCommand("/переучи " + steps.ToString())) trainingActive = true;
            else
            {
                cleanupOnlineRawAfterTrain = false;
                SetTrainingInfo("Команда не отправлена. Проверь запуск движка.", Red);
            }
        }

        private void StartSftTraining()
        {
            string file = sftFile.Text.Trim();
            if (file.Length == 0) file = "sft.jsonl";
            if (!File.Exists(Path.Combine(baseDir, file)))
            {
                MessageBox.Show("Не найден файл " + file + ". Добавь JSONL-файл в папку приложения или создай пример на странице «Файлы модели».", "SFT", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            int steps = Decimal.ToInt32(sftSteps.Value);
            if (MessageBox.Show("Запустить assistant-only SFT: " + file + ", " + steps.ToString("N0") + " шагов?\r\n\r\nПеред SFT движок создаст резервную копию базового checkpoint.", "Диалоговое дообучение", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;
            requestedSteps = steps;
            trainingActive = false;
            trainingProgress.Value = 0;
            trainingInfo.Text = "Подготовка SFT...";
            bool onlineDataset = !String.IsNullOrEmpty(onlineSftTarget) &&
                String.Equals(Path.GetFullPath(Path.Combine(baseDir, file)), Path.GetFullPath(onlineSftTarget), StringComparison.OrdinalIgnoreCase);
            cleanupOnlineSftAfterTrain = onlineCleanupRequested && onlineDataset;
            onlineTrainingStartStep = GetCurrentCheckpointStep();
            if (SendEngineCommand("sft " + file + " " + steps.ToString())) trainingActive = true;
            else
            {
                cleanupOnlineSftAfterTrain = false;
                SetTrainingInfo("Команда не отправлена. Проверь запуск движка.", Red);
            }
        }

        private void StopTraining()
        {
            if (!trainingActive)
            {
                MessageBox.Show("Сейчас обучение не запущено.", "Остановка обучения", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            trainingInfo.Text = "Получен запрос остановки. Движок завершит текущий шаг и сохранит checkpoint...";
            SendEngineCommand("стоп", true);
        }

        private void ConfirmAndSend(string command, string question)
        {
            if (MessageBox.Show(question, "Подтверждение", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes)
                SendEngineCommand(command);
        }

        private void SendChat()
        {
            string message = chatInput.Text.Trim();
            if (message.Length == 0) return;
            if (trainingActive)
            {
                AppendConsole("Чат временно недоступен: дождись завершения или останови обучение.", Red);
                return;
            }
            string oneLine = Regex.Replace(message, @"\s*\r?\n\s*", " ").Trim();
            chatInput.Clear();
            AppendChat("Вы", message, Accent);
            SendEngineCommand("чат " + oneLine);
            chatInput.Focus();
        }

        private void OnChatKeyDown(object sender, KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Enter && !e.Shift)
            {
                e.SuppressKeyPress = true;
                SendChat();
            }
        }

        private bool SendEngineCommand(string command, bool allowDuringTraining)
        {
            if (trainingActive && !allowDuringTraining && command != "стоп")
            {
                AppendConsole("Команда не отправлена: сначала дождись завершения текущего обучения или останови его.", Red);
                return false;
            }
            if (engine == null || SafeHasExited(engine))
            {
                StartEngine();
            }
            try
            {
                if (engine == null || SafeHasExited(engine) || engineInput == null)
                {
                    AppendConsole("Команда не отправлена: Rust-движок не запущен. Проверь сообщение об ошибке запуска.", Red);
                    return false;
                }
                engineInput.WriteLine(command);
                engineInput.Flush();
                AppendConsole("> " + command, Accent);
                return true;
            }
            catch (Exception ex)
            {
                SetEngineBadge("●  Движок: ошибка связи", Red);
                AppendConsole("Не удалось отправить команду: " + ex.Message, Red);
                return false;
            }
        }

        private bool SendEngineCommand(string command)
        {
            return SendEngineCommand(command, false);
        }

        private void StartEngine()
        {
            if (engine != null && !SafeHasExited(engine))
            {
                SetEngineBadge("●  Движок: запущен", Green);
                return;
            }

            string exe;
            try
            {
                exe = ResolveEmbeddedEngine();
            }
            catch (Exception ex)
            {
                SetEngineBadge("●  Движок: файл не найден", Red);
                AppendConsole("Не удалось подготовить Rust-движок: " + ex.Message, Red);
                return;
            }

            try
            {
                string cudaBin = FindCudaBin();
                if (String.IsNullOrEmpty(cudaBin))
                {
                    SetEngineBadge("●  Движок: нет CUDA/cuBLAS", Red);
                    AppendConsole("Не найдены совместимые CUDA Runtime/cuBLAS DLL. Установи CUDA Toolkit с cuBLAS или добавь его bin в CUDA_PATH/PATH.", Red);
                    return;
                }
                string kernelDll = ResolveEmbeddedKernel();
                string currentPath = Environment.GetEnvironmentVariable("PATH") ?? "";
                Environment.SetEnvironmentVariable("PATH", cudaBin + Path.PathSeparator + currentPath);

                SetEngineBadge("●  Движок: запуск", TextMuted);
                var psi = new ProcessStartInfo();
                psi.FileName = exe;
                // Refuse to silently replace an incompatible checkpoint. A 100M
                // Windows profile warm-starts from the existing 50M FULL file once.
                psi.Arguments = "--require-checkpoint";
                if (model100m)
                {
                    string targetCheckpoint = Path.Combine(baseDir, CheckpointName);
                    string sourceCheckpoint = Path.Combine(baseDir, "brain_v6_full.bin");
                    if (!File.Exists(targetCheckpoint))
                    {
                        if (!File.Exists(sourceCheckpoint))
                        {
                            SetEngineBadge("●  Движок: нет исходного checkpoint", Red);
                            AppendConsole("Для первого запуска Windows 100M нужен brain_v6_full.bin (50M FULL) или заранее созданный brain_v7_100m.bin. Запуск с нуля отключён.", Red);
                            return;
                        }
                        psi.Arguments += " --import-v6-checkpoint brain_v6_full.bin";
                    }
                }
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardInput = true;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
                psi.EnvironmentVariables["VERTYSHKA_GUI"] = "1";
                psi.EnvironmentVariables["VERTYSHKA_CUDA_KERNELS"] = kernelDll;
                psi.EnvironmentVariables["VERTYSHKA_REQUIRE_CUDA_KERNELS"] = "1";

                var started = new Process();
                started.StartInfo = psi;
                started.EnableRaisingEvents = true;
                started.Exited += delegate
                {
                    SetEngineBadge("●  Движок: остановлен", Red);
                    if (trainingActive)
                    {
                        trainingActive = false;
                        SetTrainingInfo("Движок завершился. Проверь журнал; последний сохранённый checkpoint оставлен без изменений.", Red);
                    }
                    AppendConsole("[Rust-движок завершил работу]", TextMuted);
                };
                if (!started.Start()) throw new Exception("Windows не смогла запустить Rust-движок.");

                engine = started;
                engineInput = new StreamWriter(started.StandardInput.BaseStream, new UTF8Encoding(false));
                engineInput.AutoFlush = true;
                StartReader(started.StandardOutput, TextMain, true);
                StartReader(started.StandardError, Color.FromArgb(226, 179, 111), false);
                SetEngineBadge("●  Движок: запущен", Green);
                AppendConsole("Rust-движок запущен. Режим " + (model100m ? "100M FULL" : (fullMode ? "50M FULL" : "POCKET")) + ".", Green);
            }
            catch (Exception ex)
            {
                SetEngineBadge("●  Движок: ошибка запуска", Red);
                AppendConsole("Не удалось запустить модель: " + ex.Message, Red);
            }
        }

        private bool SafeHasExited(Process process)
        {
            try { return process.HasExited; }
            catch { return true; }
        }

        private void StartReader(StreamReader reader, Color color, bool stdout)
        {
            var thread = new Thread(delegate()
            {
                try
                {
                    string line;
                    while ((line = reader.ReadLine()) != null)
                    {
                        bool protocol = stdout && HandleProtocolLine(line);
                        if (!protocol) AppendConsole(line, color);
                    }
                }
                catch (ObjectDisposedException) { }
                catch (Exception ex) { AppendConsole("[Ошибка чтения вывода]: " + ex.Message, Red); }
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private bool HandleProtocolLine(string line)
        {
            string normalized = line.Trim();
            while (normalized.StartsWith(">", StringComparison.Ordinal))
                normalized = normalized.Substring(1).TrimStart();

            if (normalized == ChatBegin)
            {
                capturingAssistant = true;
                pendingAssistant.Length = 0;
                return true;
            }
            if (capturingAssistant)
            {
                if (normalized == ChatEnd)
                {
                    capturingAssistant = false;
                    string answer = pendingAssistant.ToString().TrimEnd('\r', '\n');
                    if (answer.Length > 0) AppendChat("Vertyshka_AI", answer, Green);
                    return true;
                }
                pendingAssistant.AppendLine(line);
                return true;
            }
            if (normalized.StartsWith(EventPrefix, StringComparison.Ordinal))
            {
                HandleEngineEvent(normalized.Substring(EventPrefix.Length));
                return true;
            }

            Match loaded = Regex.Match(line, @"Загружен .*?\(шаг\s+(\d+)\)");
            if (loaded.Success)
            {
                long.TryParse(loaded.Groups[1].Value, out lastGlobalStep);
                SetTrainingInfo("Checkpoint загружен. Global step: " + lastGlobalStep.ToString("N0"), Green);
            }
            return false;
        }

        private void HandleEngineEvent(string name)
        {
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { HandleEngineEvent(name); }); } catch { }
                return;
            }
            if (name == "TRAIN_BEGIN")
            {
                trainingActive = true;
                SetTrainingInfo("Обучение запущено. Данные и checkpoint загружены.", Green);
            }
            else if (name == "TRAIN_END")
            {
                trainingActive = false;
                SetProgress(1000); // clamp to ProgressBar.Minimum..Maximum (default maximum is 100)
                ulong completedStep = GetCurrentCheckpointStep();
                bool checkpointAdvanced = completedStep > onlineTrainingStartStep;
                SetTrainingInfo(checkpointAdvanced
                    ? "Сессия обучения завершена. Новый checkpoint сохранён."
                    : "Сессия завершена без подтверждённого нового checkpoint. Данные не удалены.", checkpointAdvanced ? Green : Red);

                if (cleanupOnlineRawAfterTrain)
                {
                    cleanupOnlineRawAfterTrain = false;
                    if (checkpointAdvanced) CleanupOnlineCorpora();
                    else AppendConsole("Очистка отменена: шаг checkpoint не увеличился. Онлайн-корпуса и резервные копии оставлены.", Red);
                }

                if (onlineSftAfterRaw)
                {
                    onlineSftAfterRaw = false;
                    string nextFile = pendingOnlineSftFile;
                    int nextSteps = pendingOnlineSftSteps;
                    pendingOnlineSftFile = null;
                    pendingOnlineSftSteps = 0;
                    if (checkpointAdvanced)
                    {
                        AppendConsole("Raw pretraining завершён и checkpoint обновлён. Перехожу к онлайн SFT.", Green);
                        StartOnlineSftTraining(nextFile, nextSteps);
                        return;
                    }
                    cleanupOnlineSftAfterTrain = false;
                    AppendConsole("SFT не запускается: raw pretraining не подтвердил новый checkpoint. Данные оставлены.", Red);
                }

                if (cleanupOnlineSftAfterTrain)
                {
                    cleanupOnlineSftAfterTrain = false;
                    if (checkpointAdvanced) CleanupOnlineSft();
                    else AppendConsole("Очистка SFT отменена: checkpoint не обновился. JSONL оставлен.", Red);
                }
                RefreshFiles();
            }
        }

        private void AppendChat(string speaker, string message, Color color)
        {
            if (IsDisposed || !IsHandleCreated || chatHistory == null) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { AppendChat(speaker, message, color); }); } catch { }
                return;
            }
            try
            {
                chatHistory.SelectionStart = chatHistory.TextLength;
                chatHistory.SelectionLength = 0;
                chatHistory.SelectionColor = color;
                chatHistory.SelectionFont = new Font("Segoe UI", 9F, FontStyle.Bold);
                chatHistory.AppendText(speaker + "\r\n");
                chatHistory.SelectionColor = TextMain;
                chatHistory.SelectionFont = new Font("Segoe UI", 10F, FontStyle.Regular);
                chatHistory.AppendText(message + "\r\n\r\n");
                chatHistory.SelectionStart = chatHistory.TextLength;
                chatHistory.ScrollToCaret();
            }
            catch { }
        }

        private void AppendConsole(string line, Color color)
        {
            if (IsDisposed || !IsHandleCreated || consoleLog == null) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { AppendConsole(line, color); }); } catch { }
                return;
            }
            try
            {
                ParseTrainingLine(line);
                consoleLog.SelectionStart = consoleLog.TextLength;
                consoleLog.SelectionLength = 0;
                consoleLog.SelectionColor = color;
                consoleLog.AppendText(line + Environment.NewLine);
                consoleLog.SelectionColor = TextMain;
                if (consoleLog.TextLength > 600000)
                {
                    consoleLog.Select(0, 150000);
                    consoleLog.SelectedText = "[Начало старого журнала удалено]" + Environment.NewLine;
                }
                consoleLog.SelectionStart = consoleLog.TextLength;
                consoleLog.ScrollToCaret();
            }
            catch { }
        }

        private void ParseTrainingLine(string line)
        {
            Match m = Regex.Match(line, @"step\s+(\d+)/(\d+)\s+\(global\s+(\d+)\)\s+loss\s+([0-9]+(?:\.[0-9]+)?)");
            if (!m.Success) return;
            int localStep;
            int totalSteps;
            long globalStep;
            double loss;
            if (!Int32.TryParse(m.Groups[1].Value, out localStep) ||
                !Int32.TryParse(m.Groups[2].Value, out totalSteps) ||
                !Int64.TryParse(m.Groups[3].Value, out globalStep) ||
                !Double.TryParse(m.Groups[4].Value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out loss)) return;
            lastGlobalStep = globalStep;
            int percent = totalSteps <= 0 ? 0 : (int)Math.Max(0, Math.Min(1000, localStep * 1000.0 / totalSteps));
            SetProgress(percent);
            SetTrainingInfo("Шаг " + localStep.ToString("N0") + " / " + totalSteps.ToString("N0") +
                "  ·  global " + globalStep.ToString("N0") + "  ·  loss " + loss.ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture), Green);
        }

        private void SetProgress(int value)
        {
            if (IsDisposed || trainingProgress == null) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { SetProgress(value); }); } catch { }
                return;
            }
            trainingProgress.Value = Math.Max(trainingProgress.Minimum, Math.Min(trainingProgress.Maximum, value));
        }

        private void SetTrainingInfo(string text, Color color)
        {
            if (IsDisposed || trainingInfo == null) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { SetTrainingInfo(text, color); }); } catch { }
                return;
            }
            trainingInfo.Text = text;
            trainingInfo.ForeColor = color;
        }

        private void SetEngineBadge(string text, Color color)
        {
            if (IsDisposed || engineBadge == null) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { SetEngineBadge(text, color); }); } catch { }
                return;
            }
            engineBadge.Text = text;
            engineBadge.ForeColor = color;
        }

        private void SetGpuBadge(string text, Color color)
        {
            if (IsDisposed || gpuBadge == null) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { SetGpuBadge(text, color); }); } catch { }
                return;
            }
            gpuBadge.Text = text;
            gpuBadge.ForeColor = color;
        }

        private void RefreshGpuAsync()
        {
            var thread = new Thread(delegate()
            {
                string output = "";
                try
                {
                    var psi = new ProcessStartInfo("nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits");
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    psi.RedirectStandardOutput = true;
                    psi.RedirectStandardError = true;
                    using (Process p = Process.Start(psi))
                    {
                        output = p.StandardOutput.ReadToEnd().Trim();
                        p.WaitForExit(4000);
                        if (p.ExitCode != 0 || output.Length == 0)
                            output = p.StandardError.ReadToEnd().Trim();
                    }
                }
                catch (Exception ex) { output = ex.Message; }
                string result = output;
                if (IsDisposed || !IsHandleCreated) return;
                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        bool available = result.Length > 0 && result.IndexOf("not recognized", StringComparison.OrdinalIgnoreCase) < 0 &&
                            result.IndexOf("cannot find", StringComparison.OrdinalIgnoreCase) < 0;
                        if (available)
                        {
                            SetGpuBadge("●  GPU: NVIDIA обнаружена", Green);
                            gpuDetails.Text = "nvidia-smi: " + result + Environment.NewLine +
                                "Это проверка драйвера и доступности GPU. Фактическое использование CUDA подтверждается журналом Rust-движка.";
                        }
                        else
                        {
                            SetGpuBadge("●  GPU: не обнаружена", Red);
                            gpuDetails.Text = "nvidia-smi не вернул данные: " + result + Environment.NewLine +
                                "Проверь драйвер NVIDIA и CUDA Toolkit/cuBLAS.";
                        }
                    });
                }
                catch { }
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void RefreshFiles()
        {
            if (IsDisposed || fileRows.Count == 0) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { RefreshFiles(); }); } catch { }
                return;
            }
            string[] paths = {
                CheckpointName,
                "rus_corpus.txt", "rust_corpus.txt", "tokens_v5.txt",
                "vocab_v5.txt", "sft.jsonl", "memory.txt"
            };
            for (int i = 0; i < fileRows.Count && i < paths.Length; i++)
            {
                string path = Path.Combine(baseDir, paths[i]);
                FileInfo info = null;
                try { if (File.Exists(path)) info = new FileInfo(path); } catch { }
                if (info == null)
                {
                    fileRows[i].Text = paths[i] + ": не найден";
                    fileRows[i].ForeColor = i == 5 || i == 6 ? TextMuted : Red;
                }
                else
                {
                    fileRows[i].Text = paths[i] + ": " + FormatBytes(info.Length) + "  ·  изменён " + info.LastWriteTime.ToString("yyyy-MM-dd HH:mm");
                    fileRows[i].ForeColor = Green;
                }
            }
            string brain = Path.Combine(baseDir, CheckpointName);
            if (File.Exists(brain))
            {
                FileInfo info = new FileInfo(brain);
                checkpointInfo.Text = "Checkpoint найден: " + FormatBytes(info.Length) + "  ·  " + info.LastWriteTime.ToString("yyyy-MM-dd HH:mm");
                checkpointInfo.ForeColor = Green;
            }
            else
            {
                checkpointInfo.Text = model100m
                    ? "100M checkpoint не найден. Для первого переноса нужен brain_v6_full.bin (50M FULL)."
                    : "Checkpoint пока не найден. Новый будет создан после первых шагов обучения.";
                checkpointInfo.ForeColor = model100m ? Color.FromArgb(226, 179, 111) : TextMuted;
            }
        }

        private string FormatBytes(long bytes)
        {
            if (bytes >= 1024L * 1024L * 1024L) return (bytes / 1024.0 / 1024.0 / 1024.0).ToString("0.00") + " ГБ";
            if (bytes >= 1024L * 1024L) return (bytes / 1024.0 / 1024.0).ToString("0.0") + " МБ";
            if (bytes >= 1024L) return (bytes / 1024.0).ToString("0.0") + " КБ";
            return bytes + " Б";
        }

        private void UpdateEngineBadge()
        {
            if (engine == null) return;
            if (SafeHasExited(engine))
                SetEngineBadge("●  Движок: остановлен", Red);
        }

        private void CreateSftTemplate()
        {
            string target = Path.Combine(baseDir, "sft.jsonl");
            if (File.Exists(target))
            {
                MessageBox.Show("sft.jsonl уже существует. Я не перезаписывал его.", "SFT", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            string sample = Path.Combine(baseDir, "sft.example.jsonl");
            if (!File.Exists(sample))
            {
                MessageBox.Show("Не найден sft.example.jsonl.", "SFT", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            try
            {
                File.Copy(sample, target, false);
                RefreshFiles();
                MessageBox.Show("Создан sft.jsonl. Теперь отредактируй его и добавь собственные диалоги.", "SFT", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось создать файл: " + ex.Message, "SFT", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void OpenProjectFolder()
        {
            try { Process.Start("explorer.exe", "\"" + baseDir + "\""); }
            catch (Exception ex) { MessageBox.Show(ex.Message, "Папка проекта", MessageBoxButtons.OK, MessageBoxIcon.Error); }
        }

        private void StartProjectManager()
        {
            try
            {
                string manager = ResolveEmbeddedProjectManager();
                string powershell = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.System),
                    @"WindowsPowerShell\v1.0\powershell.exe"
                );
                if (!File.Exists(powershell)) powershell = "powershell.exe";
                var psi = new ProcessStartInfo();
                psi.FileName = powershell;
                psi.Arguments = "-NoLogo -NoProfile -ExecutionPolicy Bypass -STA -File \"" + manager + "\" -ProjectDirectory \"" + baseDir + "\"";
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = true;
                Process.Start(psi);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось открыть инструменты проекта: " + ex.Message, "Инструменты проекта", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private string ResolveEmbeddedProjectManager()
        {
            Assembly assembly = Assembly.GetExecutingAssembly();
            byte[] data;
            using (Stream resource = assembly.GetManifestResourceStream("VertyshkaProjectManager"))
            {
                if (resource == null) throw new FileNotFoundException("В EXE отсутствует встроенный менеджер проекта.");
                using (MemoryStream memory = new MemoryStream())
                {
                    resource.CopyTo(memory);
                    data = memory.ToArray();
                }
            }
            string hash;
            using (SHA256 sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(data);
                StringBuilder hex = new StringBuilder(digest.Length * 2);
                foreach (byte value in digest) hex.Append(value.ToString("x2"));
                hash = hex.ToString();
            }
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Vertyshka_AI", "project-tools", hash);
            Directory.CreateDirectory(root);
            string target = Path.Combine(root, "Project_Manager.ps1");
            bool valid = false;
            if (File.Exists(target))
            {
                try
                {
                    using (FileStream existing = File.OpenRead(target))
                    using (SHA256 sha = SHA256.Create())
                    {
                        byte[] digest = sha.ComputeHash(existing);
                        StringBuilder actual = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) actual.Append(value.ToString("x2"));
                        valid = String.Equals(actual.ToString(), hash, StringComparison.OrdinalIgnoreCase);
                    }
                }
                catch { valid = false; }
            }
            if (!valid)
            {
                string temporary = target + "." + Process.GetCurrentProcess().Id.ToString() + ".tmp";
                try
                {
                    File.WriteAllBytes(temporary, data);
                    if (File.Exists(target)) File.Replace(temporary, target, null);
                    else File.Move(temporary, target);
                }
                finally { try { if (File.Exists(temporary)) File.Delete(temporary); } catch { } }
            }
            return target;
        }

        private int GetEmbeddedBuildNumber()
        {
            try
            {
                using (Stream resource = Assembly.GetExecutingAssembly().GetManifestResourceStream("VertyshkaBuildInfo"))
                {
                    if (resource == null) return 0;
                    using (StreamReader reader = new StreamReader(resource, Encoding.ASCII))
                    {
                        string info = reader.ReadToEnd();
                        Match match = Regex.Match(info, @"(?m)^run=(\d+)\s*$");
                        int value;
                        return match.Success && Int32.TryParse(match.Groups[1].Value, out value) ? value : 0;
                    }
                }
            }
            catch { return 0; }
        }

        private void CheckForApplicationUpdateAsync()
        {
            int installedBuild = GetEmbeddedBuildNumber();
            if (installedBuild <= 0) return; // Local developer builds do not nag about releases.

            ThreadPool.QueueUserWorkItem(delegate(object state)
            {
                try
                {
                    var request = (System.Net.HttpWebRequest)System.Net.WebRequest.Create(
                        "https://api.github.com/repos/ZVertyshkaV/My-GPT-Rust/releases/latest"
                    );
                    request.Method = "GET";
                    request.UserAgent = "Vertyshka_AI-UpdateCheck";
                    request.Accept = "application/vnd.github+json";
                    request.Timeout = 8000;
                    request.ReadWriteTimeout = 8000;
                    string json;
                    using (var response = (System.Net.HttpWebResponse)request.GetResponse())
                    using (var reader = new StreamReader(response.GetResponseStream(), Encoding.UTF8))
                    {
                        json = reader.ReadToEnd();
                    }

                    Match tag = Regex.Match(json, "\"tag_name\"\\s*:\\s*\"windows-build-(\\d+)\"");
                    int availableBuild;
                    if (!tag.Success || !Int32.TryParse(tag.Groups[1].Value, out availableBuild) || availableBuild <= installedBuild)
                        return;

                    BeginInvoke((MethodInvoker)delegate
                    {
                        if (closing || IsDisposed) return;
                        DialogResult answer = MessageBox.Show(
                            "На GitHub опубликована новая сборка Vertyshka_AI (build " + availableBuild.ToString() + "). Установленная сборка: " + installedBuild.ToString() + ".\n\nОбновить приложение до FULL 100M сейчас? Checkpoint и пользовательские данные сохраняются.",
                            "Доступно обновление Vertyshka_AI",
                            MessageBoxButtons.YesNo,
                            MessageBoxIcon.Information
                        );
                        if (answer == DialogResult.Yes) StartApplicationUpdate(false);
                    });
                }
                catch
                {
                    // Offline use must not be interrupted by a failed update check.
                }
            });
        }

        private void StartApplicationUpdate()
        {
            StartApplicationUpdate(true);
        }

        private void StartApplicationUpdate(bool askBeforeInstall)
        {
            if (askBeforeInstall)
            {
                DialogResult answer = MessageBox.Show(
                    "Приложение загрузит последнюю проверенную сборку FULL 100M с GitHub.\n\nCheckpoint, корпуса, SFT-датасет и память будут сохранены. Перед обновлением движок завершит работу и сохранит checkpoint. Продолжить?",
                    "Обновление Vertyshka_AI",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question
                );
                if (answer != DialogResult.Yes) return;
            }

            try
            {
                string updater = ResolveEmbeddedUpdater();
                string powershell = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.System),
                    @"WindowsPowerShell\v1.0\powershell.exe"
                );
                if (!File.Exists(powershell)) powershell = "powershell.exe";
                var psi = new ProcessStartInfo();
                psi.FileName = powershell;
                psi.Arguments = "-NoLogo -NoProfile -ExecutionPolicy Bypass -File \"" + updater + "\" -InstallDirectory \"" + baseDir + "\" -AppPid " + Process.GetCurrentProcess().Id.ToString() + " -Mode 100M";
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = true;
                Process.Start(psi);
                Close();
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось запустить обновление: " + ex.Message, "Обновление", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private string FindCudaBin()
        {
            var pairs = new[] {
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
                    string[] versions = Directory.GetDirectories(cudaRoot, "v*");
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
            string pathValue = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string entry in pathValue.Split(Path.PathSeparator))
            {
                string clean = entry.Trim().Trim('"');
                if (clean.Length > 0) candidates.Add(clean);
            }
            foreach (string candidate in candidates)
            {
                if (!Directory.Exists(candidate)) continue;
                foreach (string[] pair in pairs)
                {
                    if (File.Exists(Path.Combine(candidate, pair[0])) && File.Exists(Path.Combine(candidate, pair[1])))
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
            if (engineBytes == null)
            {
                if (File.Exists(fallback)) return fallback;
                throw new FileNotFoundException("Внутри Vertyshka_AI.exe нет встроенного Rust-движка. Пересобери приложение через build_desktop.ps1.", fallback);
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
            bool valid = false;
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
                        valid = String.Equals(actual.ToString(), hash, StringComparison.OrdinalIgnoreCase);
                    }
                }
                catch { valid = false; }
            }
            if (!valid)
            {
                string temporary = target + "." + Process.GetCurrentProcess().Id.ToString() + ".tmp";
                try
                {
                    File.WriteAllBytes(temporary, engineBytes);
                    // Verify the fully-written temporary executable before replacing
                    // a previously cached engine. Keep the old file if validation or
                    // the atomic replacement fails.
                    using (FileStream staged = File.OpenRead(temporary))
                    using (SHA256 stagedHash = SHA256.Create())
                    {
                        byte[] digest = stagedHash.ComputeHash(staged);
                        StringBuilder stagedHex = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) stagedHex.Append(value.ToString("x2"));
                        if (!String.Equals(stagedHex.ToString(), hash, StringComparison.OrdinalIgnoreCase))
                            throw new IOException("Хэш временного Rust-движка не совпадает с ресурсом приложения.");
                    }
                    if (File.Exists(target))
                        File.Replace(temporary, target, null);
                    else
                        File.Move(temporary, target);
                }
                finally { try { if (File.Exists(temporary)) File.Delete(temporary); } catch { } }
            }
            return target;
        }

        private void EnsureEmbeddedFile(string resourceName, string fileName)
        {
            Assembly assembly = Assembly.GetExecutingAssembly();
            byte[] data;
            using (Stream resource = assembly.GetManifestResourceStream(resourceName))
            {
                if (resource == null) throw new FileNotFoundException("В EXE отсутствует ресурс " + resourceName + ".");
                using (MemoryStream memory = new MemoryStream())
                {
                    resource.CopyTo(memory);
                    data = memory.ToArray();
                }
            }

            string target = Path.Combine(baseDir, fileName);
            bool same = false;
            if (File.Exists(target))
            {
                try
                {
                    using (FileStream existing = File.OpenRead(target))
                    using (SHA256 sha = SHA256.Create())
                    {
                        byte[] digest = sha.ComputeHash(existing);
                        StringBuilder actual = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) actual.Append(value.ToString("x2"));
                        using (SHA256 expectedSha = SHA256.Create())
                        {
                            byte[] expected = expectedSha.ComputeHash(data);
                            StringBuilder expectedHex = new StringBuilder(expected.Length * 2);
                            foreach (byte value in expected) expectedHex.Append(value.ToString("x2"));
                            same = String.Equals(actual.ToString(), expectedHex.ToString(), StringComparison.OrdinalIgnoreCase);
                        }
                    }
                }
                catch { same = false; }
            }
            if (same) return;

            string temporary = target + "." + Process.GetCurrentProcess().Id.ToString() + ".embedded.tmp";
            try
            {
                File.WriteAllBytes(temporary, data);
                if (File.Exists(target)) File.Replace(temporary, target, null);
                else File.Move(temporary, target);
            }
            finally { try { if (File.Exists(temporary)) File.Delete(temporary); } catch { } }
        }

        private string ResolveEmbeddedUpdater()
        {
            Assembly assembly = Assembly.GetExecutingAssembly();
            byte[] data;
            using (Stream resource = assembly.GetManifestResourceStream("VertyshkaUpdater"))
            {
                if (resource == null) throw new FileNotFoundException("В EXE отсутствует встроенный модуль обновления.");
                using (MemoryStream memory = new MemoryStream())
                {
                    resource.CopyTo(memory);
                    data = memory.ToArray();
                }
            }

            string hash;
            using (SHA256 sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(data);
                StringBuilder hex = new StringBuilder(digest.Length * 2);
                foreach (byte value in digest) hex.Append(value.ToString("x2"));
                hash = hex.ToString();
            }
            string localRoot = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string updaterDir = Path.Combine(localRoot, "Vertyshka_AI", "updaters", hash);
            Directory.CreateDirectory(updaterDir);
            string target = Path.Combine(updaterDir, "Update_Vertyshka_AI.ps1");
            bool valid = false;
            if (File.Exists(target))
            {
                try
                {
                    using (FileStream existing = File.OpenRead(target))
                    using (SHA256 sha = SHA256.Create())
                    {
                        byte[] digest = sha.ComputeHash(existing);
                        StringBuilder actual = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) actual.Append(value.ToString("x2"));
                        valid = String.Equals(actual.ToString(), hash, StringComparison.OrdinalIgnoreCase);
                    }
                }
                catch { valid = false; }
            }
            if (!valid)
            {
                string temporary = target + "." + Process.GetCurrentProcess().Id.ToString() + ".tmp";
                try
                {
                    File.WriteAllBytes(temporary, data);
                    using (FileStream staged = File.OpenRead(temporary))
                    using (SHA256 sha = SHA256.Create())
                    {
                        byte[] digest = sha.ComputeHash(staged);
                        StringBuilder actual = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) actual.Append(value.ToString("x2"));
                        if (!String.Equals(actual.ToString(), hash, StringComparison.OrdinalIgnoreCase))
                            throw new IOException("Хэш встроенного обновлятора не совпадает.");
                    }
                    if (File.Exists(target)) File.Replace(temporary, target, null);
                    else File.Move(temporary, target);
                }
                finally { try { if (File.Exists(temporary)) File.Delete(temporary); } catch { } }
            }
            return target;
        }

        private string ResolveEmbeddedKernel()
        {
            string fallback = Path.Combine(baseDir, "vert_cuda_kernels.dll");
            byte[] kernelBytes = null;
            Assembly assembly = Assembly.GetExecutingAssembly();
            using (Stream resource = assembly.GetManifestResourceStream("VertyshkaCudaKernels"))
            {
                if (resource != null)
                {
                    using (MemoryStream memory = new MemoryStream())
                    {
                        resource.CopyTo(memory);
                        kernelBytes = memory.ToArray();
                    }
                }
            }
            if (kernelBytes == null)
            {
                if (File.Exists(fallback)) return fallback;
                throw new FileNotFoundException("Внутри Vertyshka_AI.exe нет встроенных native CUDA kernels. Пересобери приложение.", fallback);
            }

            string hash;
            using (SHA256 sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(kernelBytes);
                StringBuilder hex = new StringBuilder(digest.Length * 2);
                foreach (byte value in digest) hex.Append(value.ToString("x2"));
                hash = hex.ToString();
            }

            string localRoot = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string kernelDir = Path.Combine(localRoot, "Vertyshka_AI", "kernels", hash);
            Directory.CreateDirectory(kernelDir);
            string target = Path.Combine(kernelDir, "vert_cuda_kernels.dll");
            bool valid = false;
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
                        valid = String.Equals(actual.ToString(), hash, StringComparison.OrdinalIgnoreCase);
                    }
                }
                catch { valid = false; }
            }
            if (!valid)
            {
                string temporary = target + "." + Process.GetCurrentProcess().Id.ToString() + ".tmp";
                try
                {
                    File.WriteAllBytes(temporary, kernelBytes);
                    using (FileStream staged = File.OpenRead(temporary))
                    using (SHA256 sha = SHA256.Create())
                    {
                        byte[] digest = sha.ComputeHash(staged);
                        StringBuilder stagedHex = new StringBuilder(digest.Length * 2);
                        foreach (byte value in digest) stagedHex.Append(value.ToString("x2"));
                        if (!String.Equals(stagedHex.ToString(), hash, StringComparison.OrdinalIgnoreCase))
                            throw new IOException("Хэш временной CUDA DLL не совпадает со встроенным ресурсом.");
                    }
                    if (File.Exists(target)) File.Replace(temporary, target, null);
                    else File.Move(temporary, target);
                }
                finally { try { if (File.Exists(temporary)) File.Delete(temporary); } catch { } }
            }
            return target;
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            if (closeAllowed) return;
            if (engine == null || SafeHasExited(engine))
            {
                closeAllowed = true;
                return;
            }
            e.Cancel = true;
            if (closing) return;
            closing = true;
            SetEngineBadge("●  Движок: сохраняет checkpoint перед выходом", TextMuted);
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
                bool exited = false;
                try { exited = engine.WaitForExit(300000); } catch { exited = true; }
                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        if (exited)
                        {
                            closeAllowed = true;
                            uiTimer.Stop();
                            Close();
                        }
                        else
                        {
                            closing = false;
                            SetEngineBadge("●  Движок ещё работает", Red);
                            MessageBox.Show("Rust-движок ещё не завершил сохранение. Приложение оставлено открытым; принудительно завершать процесс не стал.", "Выход отменён", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        }
                    });
                }
                catch { }
            });
            waiter.IsBackground = true;
            waiter.Start();
        }
    }

    internal static class LabelExtensions
    {
        public static Label WithLocation(this Label label, int x, int y)
        {
            label.Location = new Point(x, y);
            label.AutoSize = true;
            return label;
        }
    }

    internal static class Program
    {
        [STAThread]
        private static void Main(string[] args)
        {
            // The desktop app defaults to FULL 100M. Packaged build metadata
            // selects POCKET/FULL 50M/100M, and explicit CLI switches take priority.
            bool full = false;
            bool model100m = true;
            bool modeArgument = false;
            if (args != null)
            {
                foreach (string arg in args)
                {
                    if (String.Equals(arg, "-pocket", StringComparison.OrdinalIgnoreCase))
                    {
                        full = false;
                        model100m = false;
                        modeArgument = true;
                    }
                    else if (String.Equals(arg, "-full", StringComparison.OrdinalIgnoreCase))
                    {
                        full = true;
                        model100m = false;
                        modeArgument = true;
                    }
                    else if (String.Equals(arg, "-100m", StringComparison.OrdinalIgnoreCase))
                    {
                        full = true;
                        model100m = true;
                        modeArgument = true;
                    }
                }
            }
            if (!modeArgument)
            {
                string modeFile = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vertyshka-build-mode.txt");
                try
                {
                    if (File.Exists(modeFile))
                    {
                        string builtMode = File.ReadAllText(modeFile).Trim();
                        if (String.Equals(builtMode, "POCKET", StringComparison.OrdinalIgnoreCase))
                        {
                            full = false;
                            model100m = false;
                        }
                        else if (String.Equals(builtMode, "FULL", StringComparison.OrdinalIgnoreCase))
                        {
                            full = true;
                            model100m = false;
                        }
                        else if (String.Equals(builtMode, "100M", StringComparison.OrdinalIgnoreCase))
                        {
                            full = true;
                            model100m = true;
                        }
                    }
                }
                catch { }
            }
            if (model100m) full = true;
            bool createdNewInstance;
            using (Mutex instance = new Mutex(true, "Local\\Vertyshka_AI_GUI", out createdNewInstance))
            {
                if (!createdNewInstance)
                {
                    MessageBox.Show(
                        "Vertyshka_AI уже запущена. Второй экземпляр не запущен, чтобы не создавать конкурирующие trainer-процессы.",
                        "Vertyshka_AI",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Information
                    );
                    return;
                }
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new MainForm(full, model100m));
            }
        }
    }
}
