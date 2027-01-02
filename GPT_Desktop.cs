using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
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
[assembly: AssemblyVersion("1.0.3.0")]
[assembly: AssemblyFileVersion("1.0.3.0")]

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
        private const string QualityBeginPrefix = "__VERTYSHKA_QUALITY_BEGIN__:";
        private const string QualityPromptPrefix = "__VERTYSHKA_QUALITY_PROMPT__:";
        private const string QualityAnswerBegin = "__VERTYSHKA_QUALITY_ANSWER_BEGIN__";
        private const string QualityAnswerEnd = "__VERTYSHKA_QUALITY_ANSWER_END__";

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
        private readonly StringBuilder pendingQualityAnswer = new StringBuilder();
        private readonly System.Windows.Forms.Timer uiTimer = new System.Windows.Forms.Timer();

        private Panel pageHost;
        private Panel chatPage;
        private Panel trainingPage;
        private Panel diagnosticsPage;
        private Panel filesPage;
        private Panel corporaPage;
        private Panel workspacePage;
        private Panel settingsPage;
        private ComboBox corpusTarget;
        private ListBox corpusStatus;
        private ListBox workspaceFiles;
        private TextBox workspacePreview;
        private Label workspaceInfo;
        private RichTextBox chatHistory;
        private RichTextBox consoleLog;
        private TextBox chatInput;
        private Button chatCandyButton;
        private Label chatFeedbackStatus;
        private string pendingChatPrompt = "";
        private string lastChatPrompt = "";
        private string lastChatAnswer = "";
        private bool chatRequestPending;
        private NumericUpDown rawSteps;
        private NumericUpDown resumeSteps;
        private NumericUpDown sftSteps;
        private TextBox sftFile;
        private ProgressBar trainingProgress;
        private Label trainingInfo;
        private Panel qualityReviewCard;
        private Label qualityReviewStepLabel;
        private Label qualityReviewPromptLabel;
        private RichTextBox qualityReviewAnswer;
        private TextBox qualityReviewCorrection;
        private FlowLayoutPanel qualityReviewButtons;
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
        private bool capturingQualityAnswer;
        private bool qualityReviewPending;
        private long pendingQualityStep;
        private string pendingQualityPrompt = "";
        private string pendingQualityText = "";
        private bool trainingActive;
        private int requestedSteps;
        private long lastGlobalStep;
        private string cachedTokenizerFingerprint;
        private bool tokenizerFingerprintLoaded;
        private bool updateCheckRunning;

        public MainForm(bool full, bool use100m)
        {
            model100m = use100m;
            fullMode = full || use100m;
            Text = "Vertyshka AI 1.0.3" + (model100m ? " · 100M" : (fullMode ? " · 50M" : " · POCKET"));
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
                AppendChat("Система", "Запускаю локальный Rust-движок. Первый старт может занять несколько секунд.", TextMuted);
                try
                {
                    EnsureEmbeddedFile("VertyshkaSftExample", "sft.example.jsonl");
                    ArchiveLegacyCheckpointsWithoutMorphBpeV6();
                }
                catch (Exception ex)
                {
                    SetEngineBadge("●  Движок: ошибка ресурсов", Red);
                    AppendConsole("Не удалось подготовить встроенные словари/ресурсы: " + ex.Message, Red);
                    return;
                }
                StartEngine();
                if (model100m) ShowPage("Обучение");
                RefreshGpuAsync();
                RefreshFiles();
                uiTimer.Interval = 5000;
                uiTimer.Tick += delegate { RefreshFiles(); UpdateEngineBadge(); };
                uiTimer.Start();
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
            corporaPage = BuildCorporaPage();
            workspacePage = BuildWorkspacePage();
            settingsPage = BuildSettingsPage();
            pageHost.Controls.Add(chatPage);
            pageHost.Controls.Add(trainingPage);
            pageHost.Controls.Add(diagnosticsPage);
            pageHost.Controls.Add(filesPage);
            pageHost.Controls.Add(corporaPage);
            pageHost.Controls.Add(workspacePage);
            pageHost.Controls.Add(settingsPage);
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
            var version = MakeLabel("AI 1.0.3  ·  RUST / CUDA", 8F, FontStyle.Bold, TextMuted);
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
            AddNav(nav, "Обучение", "Pretraining и SFT");
            AddNav(nav, "Данные", "Пять корпусов и импорт");
            AddNav(nav, "Рабочая область", "Файлы и контекст для чата");
            AddNav(nav, "Модели", "Checkpoint и экспорт GGUF");
            AddNav(nav, "Диагностика", "GPU, CUDA и журнал");
            AddNav(nav, "Настройки", "Локальный API и пути");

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
            layout.RowCount = 3;
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 44));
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

            var feedbackBar = new Panel();
            feedbackBar.Dock = DockStyle.Fill;
            feedbackBar.BackColor = Bg;
            feedbackBar.Padding = new Padding(2, 4, 2, 2);
            chatCandyButton = MakeButton("🍬 Конфетка — всё верно", Green, delegate { SaveChatCandyFeedback(); });
            chatCandyButton.Location = new Point(2, 4);
            chatCandyButton.Size = new Size(238, 34);
            chatCandyButton.Visible = false;
            chatCandyButton.Enabled = false;
            feedbackBar.Controls.Add(chatCandyButton);
            chatFeedbackStatus = MakeLabel("После ответа нажми «Конфетка», если всё верно.", 8.5F, FontStyle.Regular, TextMuted);
            chatFeedbackStatus.Location = new Point(252, 13);
            chatFeedbackStatus.AutoSize = true;
            feedbackBar.Controls.Add(chatFeedbackStatus);
            feedbackBar.Resize += delegate
            {
                chatFeedbackStatus.Left = Math.Min(252, Math.Max(2, feedbackBar.ClientSize.Width - chatFeedbackStatus.Width - 4));
            };
            layout.Controls.Add(feedbackBar, 0, 1);

            var composer = MakeCard();
            composer.Dock = DockStyle.Fill;
            composer.Margin = new Padding(0, 8, 0, 0);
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
            layout.Controls.Add(composer, 0, 2);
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

            qualityReviewCard = MakeCard();
            qualityReviewCard.Height = 374;
            qualityReviewCard.Visible = false;
            qualityReviewCard.Controls.Add(MakeLabel("Проверка качества ответа", 12F, FontStyle.Bold, TextMain));

            qualityReviewStepLabel = MakeLabel("Контрольный шаг", 9F, FontStyle.Bold, Accent);
            qualityReviewStepLabel.Location = new Point(16, 40);
            qualityReviewStepLabel.AutoSize = true;
            qualityReviewCard.Controls.Add(qualityReviewStepLabel);

            qualityReviewCard.Controls.Add(MakeLabel("Вопрос модели", 9F, FontStyle.Bold, TextMuted).WithLocation(16, 66));
            qualityReviewPromptLabel = MakeLabel("", 10F, FontStyle.Regular, TextMain);
            qualityReviewPromptLabel.Location = new Point(16, 87);
            qualityReviewPromptLabel.Size = new Size(700, 40);
            qualityReviewPromptLabel.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top;
            qualityReviewCard.Controls.Add(qualityReviewPromptLabel);

            qualityReviewCard.Controls.Add(MakeLabel("Ответ Vertyshka_AI", 9F, FontStyle.Bold, TextMuted).WithLocation(16, 132));
            qualityReviewAnswer = new RichTextBox();
            qualityReviewAnswer.Location = new Point(16, 153);
            qualityReviewAnswer.Size = new Size(700, 82);
            qualityReviewAnswer.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top;
            qualityReviewAnswer.ReadOnly = true;
            qualityReviewAnswer.WordWrap = true;
            qualityReviewAnswer.ScrollBars = RichTextBoxScrollBars.Vertical;
            qualityReviewAnswer.BorderStyle = BorderStyle.FixedSingle;
            qualityReviewAnswer.BackColor = CardAlt;
            qualityReviewAnswer.ForeColor = TextMain;
            qualityReviewAnswer.Font = new Font("Segoe UI", 9.5F);
            qualityReviewCard.Controls.Add(qualityReviewAnswer);

            qualityReviewCard.Controls.Add(MakeLabel("Как лучше ответить? (необязательно; исправление попадёт в SFT)", 9F, FontStyle.Bold, TextMuted).WithLocation(16, 242));
            qualityReviewCorrection = new TextBox();
            qualityReviewCorrection.Location = new Point(16, 263);
            qualityReviewCorrection.Size = new Size(700, 48);
            qualityReviewCorrection.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top;
            qualityReviewCorrection.Multiline = true;
            qualityReviewCorrection.AcceptsReturn = true;
            qualityReviewCorrection.ScrollBars = ScrollBars.Vertical;
            qualityReviewCorrection.MaxLength = 10000;
            qualityReviewCorrection.BorderStyle = BorderStyle.FixedSingle;
            qualityReviewCorrection.BackColor = CardAlt;
            qualityReviewCorrection.ForeColor = TextMain;
            qualityReviewCorrection.Font = new Font("Segoe UI", 9F);
            qualityReviewCard.Controls.Add(qualityReviewCorrection);

            qualityReviewButtons = new FlowLayoutPanel();
            qualityReviewButtons.Location = new Point(16, 318);
            qualityReviewButtons.Size = new Size(700, 42);
            qualityReviewButtons.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top;
            qualityReviewButtons.WrapContents = false;
            qualityReviewButtons.BackColor = CardBg;
            var qualityLike = MakeButton("👍 Нравится", Green, delegate { CompleteQualityReview("like"); });
            qualityLike.Width = 142;
            var qualityDislike = MakeButton("👎 Не нравится", Red, delegate { CompleteQualityReview("dislike"); });
            qualityDislike.Width = 160;
            var qualitySkip = MakeButton("Пропустить", CardAlt, delegate { CompleteQualityReview("skipped"); });
            qualitySkip.Width = 126;
            qualityReviewButtons.Controls.Add(qualityLike);
            qualityReviewButtons.Controls.Add(qualityDislike);
            qualityReviewButtons.Controls.Add(qualitySkip);
            qualityReviewCard.Controls.Add(qualityReviewButtons);
            qualityReviewCard.Resize += delegate
            {
                int width = Math.Max(440, qualityReviewCard.ClientSize.Width - 32);
                qualityReviewPromptLabel.Width = width;
                qualityReviewAnswer.Width = width;
                qualityReviewCorrection.Width = width;
                qualityReviewButtons.Width = width;
            };
            stack.Controls.Add(qualityReviewCard);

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
            var useQualitySft = MakeButton("SFT по оценкам", CardAlt, delegate
            {
                string feedbackSft = Path.Combine(baseDir, "quality_feedback_sft.jsonl");
                if (!File.Exists(feedbackSft))
                {
                    MessageBox.Show("Пока нет положительных оценок или исправленных ответов. Сначала оцени несколько контрольных ответов во время обучения.",
                        "SFT по отзывам", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
                else
                {
                    sftFile.Text = "quality_feedback_sft.jsonl";
                    AppendConsole("Выбран отдельный SFT-набор из оценок: " + feedbackSft, Green);
                }
            });
            useQualitySft.Location = new Point(265, 117);
            useQualitySft.Size = new Size(190, 34);
            sft.Controls.Add(useQualitySft);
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
            toolbar.Controls.Add(MakeButton("Проверить обновления", CardAlt, delegate { CheckForApplicationUpdateAsync(true); }));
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
            toolbar.Controls.Add(MakeButton("Рабочая область", CardAlt, delegate { ShowPage("Рабочая область"); }));
            page.Controls.Add(toolbar);

            var card = MakeCard();
            card.Dock = DockStyle.Fill;
            card.Padding = new Padding(18);
            card.Margin = new Padding(0, 8, 0, 0);
            var heading = MakeLabel("Файлы модели и данных", 13F, FontStyle.Bold, TextMain);
            heading.Location = new Point(18, 14);
            heading.AutoSize = true;
            card.Controls.Add(heading);
            var info = MakeLabel("Файлы отображаются только для проверки. Приложение не удаляет и не перезаписывает корпуса или checkpoint.", 9F, FontStyle.Regular, TextMuted);
            info.Location = new Point(18, 44);
            info.AutoSize = true;
            card.Controls.Add(info);

            string brain = CheckpointName;
            AddFileRow(card, "Checkpoint", brain, 88);
            AddFileRow(card, "Русский корпус", "rus_corpus.txt", 132);
            AddFileRow(card, "Rust-корпус", "rust_corpus.txt", 176);
            AddFileRow(card, "Agent-корпус", "agent_corpus.txt", 220);
            AddFileRow(card, "Math-корпус", "math_corpus.txt", 264);
            AddFileRow(card, "English-корпус", "eng_corpus.txt", 308);
            AddFileRow(card, "Токены", "tokens_v6.txt", 352);
            AddFileRow(card, "Словарь", "vocab_v6.txt", 396);
            AddFileRow(card, "SFT-датасет", "sft.jsonl", 440);
            AddFileRow(card, "Память", "memory.txt", 484);
            checkpointInfo = MakeLabel("Checkpoint будет показан здесь.", 9F, FontStyle.Bold, Green);
            checkpointInfo.Location = new Point(18, 540);
            checkpointInfo.AutoSize = true;
            card.Controls.Add(checkpointInfo);
            page.Controls.Add(card);
            toolbar.BringToFront();
            return page;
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
            if (tokenizerFingerprintLoaded && !String.IsNullOrEmpty(cachedTokenizerFingerprint))
                return cachedTokenizerFingerprint;
            tokenizerFingerprintLoaded = true;
            ulong merges;
            ulong tokens;
            if (!TryHashFileFNV1a(Path.Combine(baseDir, "vocab_v6.txt"), out merges) ||
                !TryHashFileFNV1a(Path.Combine(baseDir, "tokens_v6.txt"), out tokens))
            {
                cachedTokenizerFingerprint = null;
                tokenizerFingerprintLoaded = false;
                return null;
            }
            cachedTokenizerFingerprint = "morphbpe-v6:pt64-ws8:" + merges.ToString("x16", CultureInfo.InvariantCulture) +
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

                    return "Нет tokenizer fingerprint — требуется чистый checkpoint MorphBPE v6";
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

        private Panel BuildCorporaPage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;
            var stack = NewStack();
            page.Controls.Add(stack);

            var intro = MakeCard();
            intro.Height = 92;
            intro.Controls.Add(MakeLabel("Учебные данные", 13F, FontStyle.Bold, TextMain));
            var note = MakeLabel("Импорт заменяет только выбранный файл. Перед заменой создаётся резервная копия. Во время обучения корпуса заблокированы.", 9F, FontStyle.Regular, TextMuted);
            note.Location = new Point(16, 42);
            note.AutoSize = true;
            note.MaximumSize = new Size(850, 0);
            intro.Controls.Add(note);
            stack.Controls.Add(intro);

            var actions = MakeCard();
            actions.Height = 132;
            actions.Controls.Add(MakeLabel("Добавить или заменить корпус", 12F, FontStyle.Bold, TextMain));
            corpusTarget = new ComboBox();
            corpusTarget.DropDownStyle = ComboBoxStyle.DropDownList;
            corpusTarget.Items.AddRange(new object[] {
                "Русский — rus_corpus.txt",
                "Rust — rust_corpus.txt",
                "Agent — agent_corpus.txt",
                "Математика — math_corpus.txt",
                "English — eng_corpus.txt"
            });
            corpusTarget.SelectedIndex = 0;
            corpusTarget.Location = new Point(16, 54);
            corpusTarget.Size = new Size(310, 30);
            corpusTarget.BackColor = CardAlt;
            corpusTarget.ForeColor = TextMain;
            actions.Controls.Add(corpusTarget);
            var import = MakeButton("Импортировать файл…", Accent, delegate { ImportCorpus(); });
            import.Location = new Point(344, 49);
            import.Size = new Size(200, 40);
            actions.Controls.Add(import);
            var refresh = MakeButton("Обновить список", CardAlt, delegate { RefreshCorpusList(); });
            refresh.Location = new Point(558, 49);
            refresh.Size = new Size(170, 40);
            actions.Controls.Add(refresh);
            stack.Controls.Add(actions);

            var listCard = MakeCard();
            listCard.Height = 350;
            listCard.Controls.Add(MakeLabel("Состояние корпусов", 12F, FontStyle.Bold, TextMain));
            corpusStatus = new ListBox();
            corpusStatus.Location = new Point(16, 48);
            corpusStatus.Size = new Size(820, 270);
            corpusStatus.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Bottom;
            corpusStatus.BackColor = CardAlt;
            corpusStatus.ForeColor = TextMain;
            corpusStatus.BorderStyle = BorderStyle.FixedSingle;
            corpusStatus.Font = new Font("Consolas", 9F);
            listCard.Controls.Add(corpusStatus);
            stack.Controls.Add(listCard);
            page.Resize += delegate { ResizeStackCards(stack); };
            ResizeStackCards(stack);
            RefreshCorpusList();
            return page;
        }

        private void RefreshCorpusList()
        {
            if (corpusStatus == null || corpusStatus.IsDisposed) return;
            corpusStatus.Items.Clear();
            string[] names = { "rus_corpus.txt", "rust_corpus.txt", "agent_corpus.txt", "math_corpus.txt", "eng_corpus.txt" };
            string[] labels = { "Русский", "Rust", "Agent", "Математика", "English" };
            for (int i = 0; i < names.Length; i++)
            {
                string path = Path.Combine(baseDir, names[i]);
                if (!File.Exists(path))
                    corpusStatus.Items.Add(labels[i] + " | НЕ НАЙДЕН | " + names[i]);
                else
                {
                    FileInfo info = new FileInfo(path);
                    corpusStatus.Items.Add(labels[i] + " | " + FormatBytes(info.Length) + " | " +
                        info.LastWriteTime.ToString("yyyy-MM-dd HH:mm") + " | " + names[i]);
                }
            }
            string memory = Path.Combine(baseDir, "memory.txt");
            corpusStatus.Items.Add(File.Exists(memory)
                ? "Память | " + FormatBytes(new FileInfo(memory).Length) + " | memory.txt"
                : "Память | не создана | memory.txt");
            string sft = Path.Combine(baseDir, "sft.jsonl");
            corpusStatus.Items.Add(File.Exists(sft)
                ? "SFT | " + FormatBytes(new FileInfo(sft).Length) + " | sft.jsonl"
                : "SFT | не создан | sft.jsonl");
        }

        private void ImportCorpus()
        {
            if (trainingActive)
            {
                MessageBox.Show("Нельзя менять корпус во время обучения. Сначала останови обучение с сохранением.",
                    "Импорт корпуса", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (corpusTarget == null || corpusTarget.SelectedIndex < 0) return;
            string[] names = { "rus_corpus.txt", "rust_corpus.txt", "agent_corpus.txt", "math_corpus.txt", "eng_corpus.txt" };
            string targetName = names[corpusTarget.SelectedIndex];
            using (var dialog = new OpenFileDialog())
            {
                dialog.Title = "Выбери UTF-8 текстовый корпус для " + targetName;
                dialog.Filter = "Текстовые файлы (*.txt;*.text;*.md)|*.txt;*.text;*.md|Все файлы (*.*)|*.*";
                dialog.CheckFileExists = true;
                dialog.Multiselect = false;
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                string temporary = Path.Combine(baseDir, targetName + ".importing");
                try
                {
                    var sourceInfo = new FileInfo(dialog.FileName);
                    if (sourceInfo.Length <= 0) throw new InvalidDataException("Выбран пустой файл.");
                    using (var reader = new StreamReader(dialog.FileName, new UTF8Encoding(false, true), false))
                    {
                        char[] buffer = new char[8192];
                        bool hasText = false;
                        int read;
                        while ((read = reader.Read(buffer, 0, buffer.Length)) > 0)
                        {
                            hasText = true;
                            for (int i = 0; i < read; i++)
                                if (buffer[i] == '\0') throw new InvalidDataException("Файл похож на бинарный, а не текстовый корпус.");
                        }
                        if (!hasText) throw new InvalidDataException("Файл не содержит текста.");
                    }
                    string destination = Path.Combine(baseDir, targetName);
                    if (File.Exists(destination))
                    {
                        if (MessageBox.Show("Заменить " + targetName + "? Старый файл будет сохранён рядом как резервная копия.",
                            "Подтверждение замены", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;
                        string backup = destination + ".backup_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture);
                        File.Copy(dialog.FileName, temporary, true);
                        File.Replace(temporary, destination, backup);
                        AppendConsole("Корпус заменён атомарно; резервная копия: " + Path.GetFileName(backup), TextMuted);
                    }
                    else
                    {
                        File.Copy(dialog.FileName, temporary, true);
                        File.Move(temporary, destination);
                    }
                    AppendConsole("Импортирован корпус " + targetName + " (" + FormatBytes(new FileInfo(destination).Length) + ").", Green);
                    RefreshCorpusList();
                    RefreshFiles();
                }
                catch (Exception ex)
                {
                    try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
                    MessageBox.Show("Не удалось импортировать корпус: " + ex.Message,
                        "Импорт корпуса", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            }
        }

        private string WorkspaceRoot
        {
            get { return Path.Combine(baseDir, "workspace"); }
        }

        private Panel BuildWorkspacePage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;
            var toolbar = new FlowLayoutPanel();
            toolbar.Dock = DockStyle.Top;
            toolbar.Height = 54;
            toolbar.WrapContents = false;
            toolbar.AutoScroll = true;
            toolbar.BackColor = Bg;
            toolbar.Controls.Add(MakeButton("Обновить", Accent, delegate { RefreshWorkspaceFiles(); }));
            toolbar.Controls.Add(MakeButton("Новый файл", CardAlt, delegate { CreateWorkspaceFile(); }));
            toolbar.Controls.Add(MakeButton("Сохранить", CardAlt, delegate { SaveWorkspaceFile(); }));
            toolbar.Controls.Add(MakeButton("Открыть папку", CardAlt, delegate { OpenWorkspaceFolder(); }));
            toolbar.Controls.Add(MakeButton("Передать в чат", Green, delegate { SendWorkspaceToChat(); }));
            page.Controls.Add(toolbar);

            var layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.ColumnCount = 2;
            layout.RowCount = 1;
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 250));
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            layout.Padding = new Padding(0, 8, 0, 0);
            page.Controls.Add(layout);
            var left = MakeCard();
            left.Dock = DockStyle.Fill;
            left.Margin = new Padding(0, 0, 8, 0);
            left.Controls.Add(MakeLabel("Файлы workspace", 11F, FontStyle.Bold, TextMain));
            workspaceFiles = new ListBox();
            workspaceFiles.Location = new Point(12, 42);
            workspaceFiles.Size = new Size(210, 500);
            workspaceFiles.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            workspaceFiles.BackColor = CardAlt;
            workspaceFiles.ForeColor = TextMain;
            workspaceFiles.BorderStyle = BorderStyle.FixedSingle;
            workspaceFiles.SelectedIndexChanged += delegate { LoadWorkspaceFile(); };
            left.Controls.Add(workspaceFiles);
            layout.Controls.Add(left, 0, 0);

            var right = MakeCard();
            right.Dock = DockStyle.Fill;
            right.Margin = new Padding(0);
            workspaceInfo = MakeLabel("Выбери текстовый файл в workspace.", 9F, FontStyle.Regular, TextMuted);
            workspaceInfo.Dock = DockStyle.Top;
            workspaceInfo.Height = 28;
            right.Controls.Add(workspaceInfo);
            workspacePreview = new TextBox();
            workspacePreview.Multiline = true;
            workspacePreview.AcceptsReturn = true;
            workspacePreview.AcceptsTab = true;
            workspacePreview.ScrollBars = ScrollBars.Both;
            workspacePreview.WordWrap = false;
            workspacePreview.Dock = DockStyle.Fill;
            workspacePreview.Font = new Font("Consolas", 9F);
            workspacePreview.BackColor = CardAlt;
            workspacePreview.ForeColor = TextMain;
            workspacePreview.BorderStyle = BorderStyle.FixedSingle;
            right.Controls.Add(workspacePreview);
            layout.Controls.Add(right, 1, 0);
            toolbar.BringToFront();
            RefreshWorkspaceFiles();
            return page;
        }

        private void RefreshWorkspaceFiles()
        {
            if (workspaceFiles == null || workspaceFiles.IsDisposed) return;
            try
            {
                Directory.CreateDirectory(WorkspaceRoot);
                var workspaceDirectory = new DirectoryInfo(WorkspaceRoot);
                if ((workspaceDirectory.Attributes & FileAttributes.ReparsePoint) != 0)
                    throw new InvalidOperationException("Папка workspace не может быть ссылкой на другой каталог.");
                workspaceFiles.Items.Clear();
                foreach (string file in Directory.GetFiles(WorkspaceRoot, "*", SearchOption.TopDirectoryOnly))
                {
                    FileInfo info = new FileInfo(file);
                    if ((info.Attributes & FileAttributes.ReparsePoint) != 0) continue;
                    workspaceFiles.Items.Add(info.Name);
                }
                if (workspaceFiles.Items.Count == 0)
                    workspaceInfo.Text = "Папка workspace пуста. Создай текстовый файл.";
            }
            catch (Exception ex)
            {
                workspaceInfo.Text = "Ошибка workspace: " + ex.Message;
            }
        }

        private string SelectedWorkspacePath()
        {
            if (workspaceFiles == null || workspaceFiles.SelectedItem == null) return null;
            string name = Convert.ToString(workspaceFiles.SelectedItem, CultureInfo.InvariantCulture);
            if (String.IsNullOrWhiteSpace(name) || name != Path.GetFileName(name)) return null;
            var rootInfo = new DirectoryInfo(WorkspaceRoot);
            if ((rootInfo.Attributes & FileAttributes.ReparsePoint) != 0) return null;
            string path = Path.GetFullPath(Path.Combine(WorkspaceRoot, name));
            string root = Path.GetFullPath(WorkspaceRoot) + Path.DirectorySeparatorChar;
            if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase)) return null;
            if (File.Exists(path) && (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0) return null;
            return path;
        }

        private void LoadWorkspaceFile()
        {
            string path = SelectedWorkspacePath();
            if (path == null || workspacePreview == null) return;
            try
            {
                FileInfo info = new FileInfo(path);
                if (info.Length > 262144)
                {
                    workspacePreview.Text = "";
                    workspaceInfo.Text = "Файл больше 256 КБ. Просмотр и передача в чат отключены для защиты памяти.";
                    return;
                }
                workspacePreview.Text = File.ReadAllText(path, new UTF8Encoding(false, true));
                workspaceInfo.Text = Path.GetFileName(path) + " | " + FormatBytes(info.Length) + " | только файлы внутри workspace";
            }
            catch (Exception ex)
            {
                workspacePreview.Text = "";
                workspaceInfo.Text = "Не удалось открыть файл как UTF-8 текст: " + ex.Message;
            }
        }

        private void CreateWorkspaceFile()
        {
            Directory.CreateDirectory(WorkspaceRoot);
            if ((new DirectoryInfo(WorkspaceRoot).Attributes & FileAttributes.ReparsePoint) != 0)
            {
                MessageBox.Show("Папка workspace не может быть ссылкой на другой каталог.", "Workspace", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            using (var dialog = new SaveFileDialog())
            {
                dialog.Title = "Создать файл внутри workspace";
                dialog.InitialDirectory = WorkspaceRoot;
                dialog.FileName = "notes.txt";
                dialog.Filter = "Текстовые файлы (*.txt)|*.txt";
                dialog.OverwritePrompt = false;
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                try
                {
                    string selected = Path.GetFullPath(dialog.FileName);
                    string root = Path.GetFullPath(WorkspaceRoot) + Path.DirectorySeparatorChar;
                    if (!selected.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidOperationException("Файл можно создавать только внутри workspace.");
                    if (File.Exists(selected))
                        throw new IOException("Файл уже существует. Выбери другое имя.");
                    File.WriteAllText(selected, "", new UTF8Encoding(false));
                    RefreshWorkspaceFiles();
                    string name = Path.GetFileName(selected);
                    workspaceFiles.SelectedItem = name;
                    workspacePreview.Focus();
                }
                catch (Exception ex)
                {
                    MessageBox.Show("Не удалось создать файл: " + ex.Message, "Workspace", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            }
        }

        private void SaveWorkspaceFile()
        {
            string path = SelectedWorkspacePath();
            if (path == null || workspacePreview == null)
            {
                MessageBox.Show("Сначала выбери файл в workspace.", "Workspace", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            try
            {
                File.WriteAllText(path, workspacePreview.Text, new UTF8Encoding(false));
                workspaceInfo.Text = Path.GetFileName(path) + " | сохранено | UTF-8";
                AppendConsole("Сохранён файл workspace: " + Path.GetFileName(path), Green);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось сохранить файл: " + ex.Message, "Workspace", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void OpenWorkspaceFolder()
        {
            try
            {
                Directory.CreateDirectory(WorkspaceRoot);
                if ((new DirectoryInfo(WorkspaceRoot).Attributes & FileAttributes.ReparsePoint) != 0)
                    throw new InvalidOperationException("Папка workspace не может быть ссылкой на другой каталог.");
                Process.Start("explorer.exe", "\"" + WorkspaceRoot + "\"");
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось открыть workspace: " + ex.Message, "Workspace", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void SendWorkspaceToChat()
        {
            string path = SelectedWorkspacePath();
            if (path == null || workspacePreview == null) return;
            if (workspacePreview.Text.Length > 12000)
            {
                MessageBox.Show("Для передачи в чат сократи текст до 12 000 символов.",
                    "Workspace", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            chatInput.Text = "Проанализируй файл " + Path.GetFileName(path) + ":\r\n" + workspacePreview.Text;
            ShowPage("Чат");
            chatInput.Focus();
        }

        private Panel BuildSettingsPage()
        {
            var page = new Panel();
            page.Dock = DockStyle.Fill;
            page.BackColor = Bg;
            var stack = NewStack();
            page.Controls.Add(stack);

            var profile = MakeCard();
            profile.Height = 124;
            profile.Controls.Add(MakeLabel("Активный профиль модели", 12F, FontStyle.Bold, TextMain));
            string profileName = model100m ? "FULL 100M | 99,6 млн параметров" : (fullMode ? "FULL 50M" : "POCKET");
            var profileText = MakeLabel(profileName + " | context 2048 | MorphBPE v6",
                10F, FontStyle.Bold, Green);
            profileText.Location = new Point(16, 48);
            profileText.AutoSize = true;
            profile.Controls.Add(profileText);
            var profileNote = MakeLabel("Профиль фиксируется при сборке приложения. Для смены размера модели нужна отдельная сборка; текущий checkpoint не переключается автоматически.",
                9F, FontStyle.Regular, TextMuted);
            profileNote.Location = new Point(16, 78);
            profileNote.AutoSize = true;
            profileNote.MaximumSize = new Size(850, 0);
            profile.Controls.Add(profileNote);
            stack.Controls.Add(profile);

            var api = MakeCard();
            api.Height = 154;
            api.Controls.Add(MakeLabel("Локальный OpenAI-compatible API", 12F, FontStyle.Bold, TextMain));
            var apiNote = MakeLabel("Адрес: http://127.0.0.1:8000/v1/chat/completions | доступ только с этого компьютера.",
                9F, FontStyle.Regular, TextMuted);
            apiNote.Location = new Point(16, 43);
            apiNote.AutoSize = true;
            api.Controls.Add(apiNote);
            var startApi = MakeButton("Запустить API :8000", Accent, delegate
            {
                if (SendEngineCommand("api 8000"))
                    AppendConsole("Запрошен запуск локального API на 127.0.0.1:8000.", Green);
            });
            startApi.Location = new Point(16, 78);
            startApi.Size = new Size(205, 40);
            api.Controls.Add(startApi);
            var stopApi = MakeButton("Остановить API", Red, delegate { StopLocalApi(); });
            stopApi.Location = new Point(236, 78);
            stopApi.Size = new Size(170, 40);
            api.Controls.Add(stopApi);
            stack.Controls.Add(api);

            var folders = MakeCard();
            folders.Height = 108;
            folders.Controls.Add(MakeLabel("Папки приложения", 12F, FontStyle.Bold, TextMain));
            var openAppFolder = MakeButton("Открыть папку приложения", CardAlt, delegate { OpenProjectFolder(); });
            openAppFolder.Location = new Point(16, 48);
            folders.Controls.Add(openAppFolder);
            var openWorkspace = MakeButton("Открыть workspace", CardAlt, delegate { OpenWorkspaceFolder(); });
            openWorkspace.Location = new Point(236, 48);
            folders.Controls.Add(openWorkspace);
            var checkGpu = MakeButton("Проверить GPU", CardAlt, delegate { RefreshGpuAsync(); });
            checkGpu.Location = new Point(426, 48);
            folders.Controls.Add(checkGpu);
            stack.Controls.Add(folders);

            var safety = MakeCard();
            safety.Height = 92;
            safety.Controls.Add(MakeLabel("Безопасность", 12F, FontStyle.Bold, TextMain));
            var safetyText = MakeLabel("Файловые операции интерфейса ограничены отдельной папкой workspace. Произвольные PowerShell-команды не выполняются.",
                9F, FontStyle.Regular, TextMuted);
            safetyText.Location = new Point(16, 42);
            safetyText.AutoSize = true;
            safetyText.MaximumSize = new Size(850, 0);
            safety.Controls.Add(safetyText);
            stack.Controls.Add(safety);

            page.Resize += delegate { ResizeStackCards(stack); };
            ResizeStackCards(stack);
            return page;
        }

        private void StopLocalApi()
        {
            var thread = new Thread(delegate()
            {
                string message;
                try
                {
                    var request = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:8000/admin/shutdown");
                    request.Method = "POST";
                    request.Timeout = 3000;
                    using (var response = request.GetResponse())
                        message = "Запрос остановки API отправлен. HTTP " + ((HttpWebResponse)response).StatusCode.ToString();
                }
                catch (Exception ex) { message = "API не ответил или уже остановлен: " + ex.Message; }
                AppendConsole(message, TextMuted);
            });
            thread.IsBackground = true;
            thread.Start();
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
            filesPage.Visible = title == "Модели";
            corporaPage.Visible = title == "Данные";
            workspacePage.Visible = title == "Рабочая область";
            settingsPage.Visible = title == "Настройки";
            if (title == "Чат") chatPage.BringToFront();
            if (title == "Обучение") trainingPage.BringToFront();
            if (title == "Диагностика") diagnosticsPage.BringToFront();
            if (title == "Модели") filesPage.BringToFront();
            if (title == "Данные") corporaPage.BringToFront();
            if (title == "Рабочая область") workspacePage.BringToFront();
            if (title == "Настройки") settingsPage.BringToFront();
            pageTitle.Text = title;
            pageSubtitle.Text =
                title == "Чат" ? "Диалог с локальной моделью Vertyshka_AI." :
                title == "Обучение" ? "Raw pretraining, продолжение и диалоговое SFT." :
                title == "Данные" ? "Импортируй и контролируй все пять учебных корпусов." :
                title == "Рабочая область" ? "Локальные файлы проекта; содержимое можно передать модели в чат." :
                title == "Модели" ? "Checkpoint, резервные копии, словари и экспорт GGUF." :
                title == "Настройки" ? "Профиль модели, локальный API и каталоги приложения." :
                "Состояние GPU/CUDA, тесты Rust-движка и технический журнал.";
            foreach (Button button in navigation)
            {
                bool selected = button.Text.StartsWith(title, StringComparison.Ordinal);
                button.BackColor = selected ? Color.FromArgb(36, 57, 82) : CardBg;
                button.FlatAppearance.BorderColor = selected ? Accent : Border;
            }
            if (title == "Модели") RefreshFiles();
            if (title == "Диагностика" || title == "Настройки") RefreshGpuAsync();
            if (title == "Данные") RefreshCorpusList();
            if (title == "Рабочая область") RefreshWorkspaceFiles();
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
            if (SendEngineCommand("обучи " + steps.ToString())) trainingActive = true;
            else SetTrainingInfo("Команда не отправлена. Проверь запуск движка.", Red);
        }

        private void StartResumeTraining()
        {
            int steps = Decimal.ToInt32(resumeSteps.Value);
            if (MessageBox.Show("Добавить ещё " + steps.ToString("N0") + " шагов к текущему checkpoint?", "Продолжить обучение", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
            requestedSteps = steps;
            trainingActive = false;
            trainingProgress.Value = 0;
            trainingInfo.Text = "Подготовка продолжения обучения...";
            if (SendEngineCommand("/переучи " + steps.ToString())) trainingActive = true;
            else SetTrainingInfo("Команда не отправлена. Проверь запуск движка.", Red);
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
            if (SendEngineCommand("sft " + file + " " + steps.ToString())) trainingActive = true;
            else SetTrainingInfo("Команда не отправлена. Проверь запуск движка.", Red);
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
            if (chatRequestPending)
            {
                AppendConsole("Дождись завершения текущего ответа перед отправкой следующего вопроса.", Red);
                return;
            }
            string oneLine = Regex.Replace(message, @"\s*\r?\n\s*", " ").Trim();
            chatInput.Clear();
            AppendChat("Вы", message, Accent);
            pendingChatPrompt = message;
            lastChatPrompt = "";
            lastChatAnswer = "";
            chatCandyButton.Visible = false;
            chatCandyButton.Enabled = false;
            chatFeedbackStatus.Text = "Ожидаю завершения ответа модели...";
            chatRequestPending = true;
            if (!SendEngineCommand("чат " + oneLine))
            {
                chatRequestPending = false;
                chatFeedbackStatus.Text = "Команда не отправлена. Проверь состояние движка.";
            }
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

        private void ArchiveLegacyCheckpointsWithoutMorphBpeV6()
        {
            string tokenPath = Path.Combine(baseDir, "tokens_v6.txt");
            string vocabPath = Path.Combine(baseDir, "vocab_v6.txt");
            bool tokenizerReady = File.Exists(tokenPath) && File.Exists(vocabPath)
                && new FileInfo(tokenPath).Length > 0 && new FileInfo(vocabPath).Length > 0;

            bool incompatibleCheckpoint = false;
            string activeCheckpoint = Path.Combine(baseDir, CheckpointName);
            if (tokenizerReady && File.Exists(activeCheckpoint))
            {
                bool compatible;
                string status = InspectCheckpoint(activeCheckpoint, out compatible);
                incompatibleCheckpoint = !compatible &&
                    (status.IndexOf("fingerprint", StringComparison.OrdinalIgnoreCase) >= 0);
            }
            if (tokenizerReady && !incompatibleCheckpoint) return;

            string stamp = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture);
            var candidates = new List<string>();
            candidates.AddRange(new[]
            {
                CheckpointName,
                CheckpointName + ".best.bin",
                CheckpointName + ".best.bin.val",
                CheckpointName + ".best.bin.previous.bin",
                CheckpointName + ".sft_best.bin",
                CheckpointName + ".sft_best.bin.val",
                CheckpointName + ".sft_best.bin.previous.bin"
            });
            candidates.AddRange(Directory.GetFiles(baseDir, CheckpointName + ".pre_sft_*.bin"));
            candidates.AddRange(Directory.GetFiles(baseDir, CheckpointName + ".restore_backup_*"));

            int archivedCount = 0;
            var seenPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string candidate in candidates)
            {
                string source = Path.IsPathRooted(candidate) ? candidate : Path.Combine(baseDir, candidate);
                if (!seenPaths.Add(source) || !File.Exists(source)) continue;
                string destination = source + ".legacy_no_morphbpe6_" + stamp;
                int suffix = 1;
                while (File.Exists(destination))
                {
                    destination = source + ".legacy_no_morphbpe6_" + stamp + "_" +
                        suffix.ToString(CultureInfo.InvariantCulture);
                    suffix++;
                }

                // Preserve old model state; abort startup if it cannot be archived.
                File.Move(source, destination);
                archivedCount++;
                AppendConsole("Старый checkpoint сохранён без удаления: " + Path.GetFileName(destination), TextMuted);
            }

            if (archivedCount > 0)
                AppendConsole("Старые веса несовместимы с MorphBPE v6. Новая модель будет обучаться с нуля.", TextMuted);
            else if (!tokenizerReady)
                AppendConsole("MorphBPE v6 ещё не построен. Новый словарь будет создан из русско- и Rust-корпуса до начала обучения.", TextMuted);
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
                psi.Arguments = "--require-checkpoint --auto-train-to 50000";
                if (model100m)
                {
                    string targetCheckpoint = Path.Combine(baseDir, CheckpointName);
                    if (!File.Exists(targetCheckpoint))
                    {
                        AppendConsole("Checkpoint 100M не найден. Создаю модель с нуля; сначала Rust построит MorphBPE v6 из корпусов, затем начнётся raw pretraining до global step 50 000.", TextMuted);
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

            if (normalized.StartsWith(QualityBeginPrefix, StringComparison.Ordinal))
            {
                long.TryParse(normalized.Substring(QualityBeginPrefix.Length), out pendingQualityStep);
                return true;
            }
            if (normalized.StartsWith(QualityPromptPrefix, StringComparison.Ordinal))
            {
                pendingQualityPrompt = normalized.Substring(QualityPromptPrefix.Length);
                return true;
            }
            if (normalized == QualityAnswerBegin)
            {
                capturingQualityAnswer = true;
                pendingQualityAnswer.Length = 0;
                return true;
            }
            if (capturingQualityAnswer)
            {
                if (normalized == QualityAnswerEnd)
                {
                    capturingQualityAnswer = false;
                    ShowQualityReview(
                        pendingQualityStep,
                        pendingQualityPrompt,
                        pendingQualityAnswer.ToString().TrimEnd('\r', '\n'));
                    return true;
                }
                pendingQualityAnswer.AppendLine(line);
                return true;
            }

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
                    string prompt = pendingChatPrompt;
                    try
                    {
                        if (!IsDisposed && IsHandleCreated)
                        {
                            BeginInvoke((MethodInvoker)delegate
                            {
                                chatRequestPending = false;
                                if (answer.Length > 0 && !closing)
                                {
                                    AppendChat("Vertyshka_AI", answer, Green);
                                    lastChatPrompt = prompt;
                                    lastChatAnswer = answer;
                                    chatCandyButton.Text = "🍬 Конфетка — всё верно";
                                    chatCandyButton.Enabled = true;
                                    chatCandyButton.Visible = true;
                                    chatFeedbackStatus.Text = "Подтверди конфеткой, если ответ точный и полезный.";
                                }
                                pendingChatPrompt = "";
                            });
                        }
                    }
                    catch (InvalidOperationException) { }
                    catch (ObjectDisposedException) { }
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
                SetTrainingInfo("Подготовка корпуса / обучение запущено. Можно остановить с сохранением.", Green);
            }
            else if (name == "TRAIN_END")
            {
                trainingActive = false;
                SetProgress(1000); // clamp to ProgressBar.Minimum..Maximum (default maximum is 100)
                SetTrainingInfo("Сессия обучения завершена. Checkpoint сохранён движком.", Green);
                RefreshFiles();
            }
        }

        private void ShowQualityReview(long globalStep, string prompt, string answer)
        {
            if (IsDisposed || !IsHandleCreated || closing) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((MethodInvoker)delegate { ShowQualityReview(globalStep, prompt, answer); }); } catch { }
                return;
            }

            // Keep the UI to one visible card. An unanswered older sample is
            // explicitly recorded as skipped rather than silently overwritten.
            if (qualityReviewPending) CompleteQualityReview("skipped");

            pendingQualityStep = globalStep;
            pendingQualityPrompt = prompt ?? "";
            pendingQualityText = answer ?? "";
            qualityReviewPending = true;

            qualityReviewStepLabel.Text = "Контрольная проверка · global step " + globalStep.ToString("N0");
            qualityReviewPromptLabel.Text = pendingQualityPrompt;
            qualityReviewAnswer.Text = pendingQualityText.Length == 0 ? "(Пустой ответ)" : pendingQualityText;
            qualityReviewAnswer.SelectionStart = 0;
            qualityReviewAnswer.SelectionLength = 0;
            qualityReviewCorrection.Clear();
            qualityReviewCard.Visible = true;
            ShowPage("Обучение");
            SetTrainingInfo("Оцени ответ модели на шаге " + globalStep.ToString("N0") + ". Оценка сохранится отдельно от checkpoint.", Accent);
            qualityReviewCard.BringToFront();
        }

        private string EscapeQualityJson(string value)
        {
            if (value == null) return "";
            var escaped = new StringBuilder(value.Length + 16);
            foreach (char ch in value)
            {
                switch (ch)
                {
                    case '\\': escaped.Append("\\\\"); break;
                    case '"': escaped.Append("\\\""); break;
                    case '\b': escaped.Append("\\b"); break;
                    case '\f': escaped.Append("\\f"); break;
                    case '\n': escaped.Append("\\n"); break;
                    case '\r': escaped.Append("\\r"); break;
                    case '\t': escaped.Append("\\t"); break;
                    default:
                        if (ch < 0x20)
                        {
                            escaped.Append("\\u");
                            escaped.Append(((int)ch).ToString("x4", CultureInfo.InvariantCulture));
                        }
                        else
                        {
                            escaped.Append(ch);
                        }
                        break;
                }
            }
            return escaped.ToString();
        }

        private void AppendQualityJsonLine(string path, string json)
        {
            using (var stream = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.Read))
            using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
            {
                writer.WriteLine(json);
                writer.Flush();
                stream.Flush(true);
            }
        }

        private void CompleteQualityReview(string rating)
        {
            if (!qualityReviewPending) return;

            string correction = qualityReviewCorrection == null ? "" : qualityReviewCorrection.Text.Trim();
            string profile = model100m ? "FULL_100M" : (fullMode ? "FULL_50M" : "POCKET_50M");
            string createdUtc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
            string feedbackPath = Path.Combine(baseDir, "quality_feedback.jsonl");
            string rawRecord = "{"
                + "\"schema\":\"vertyshka-quality-v1\","
                + "\"created_utc\":\"" + EscapeQualityJson(createdUtc) + "\","
                + "\"model\":\"" + profile + "\","
                + "\"global_step\":" + pendingQualityStep.ToString(CultureInfo.InvariantCulture) + ","
                + "\"rating\":\"" + EscapeQualityJson(rating) + "\","
                + "\"prompt\":\"" + EscapeQualityJson(pendingQualityPrompt) + "\","
                + "\"answer\":\"" + EscapeQualityJson(pendingQualityText) + "\","
                + "\"correction\":\"" + EscapeQualityJson(correction) + "\""
                + "}";

            try
            {
                AppendQualityJsonLine(feedbackPath, rawRecord);
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Не удалось сохранить оценку. Карточка оставлена открытой.\r\n" + ex.Message,
                    "Оценка ответа",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }

            // Only liked answers or an explicit user correction become positive
            // SFT targets. A disliked raw model answer is never trained as good.
            string supervisedAnswer = "";
            if (rating == "like")
                supervisedAnswer = correction.Length > 0 ? correction : pendingQualityText;
            else if (rating == "dislike" && correction.Length > 0)
                supervisedAnswer = correction;

            bool addedToSft = false;
            if (supervisedAnswer.Trim().Length > 0)
            {
                string sftPath = Path.Combine(baseDir, "quality_feedback_sft.jsonl");
                string sftRecord = "{\"messages\":["
                    + "{\"role\":\"user\",\"content\":\"" + EscapeQualityJson(pendingQualityPrompt) + "\"},"
                    + "{\"role\":\"assistant\",\"content\":\"" + EscapeQualityJson(supervisedAnswer) + "\"}"
                    + "]}";
                try
                {
                    AppendQualityJsonLine(sftPath, sftRecord);
                    addedToSft = true;
                }
                catch (Exception ex)
                {
                    AppendConsole("Оценка сохранена, но SFT-пример не удалось добавить: " + ex.Message, Red);
                }
            }

            long savedStep = pendingQualityStep;
            qualityReviewPending = false;
            qualityReviewCard.Visible = false;
            qualityReviewCorrection.Clear();

            string status = rating == "like" ? "Ответ понравился." :
                rating == "dislike" ? "Ответ отмечен как плохой." : "Проверка пропущена.";
            if (addedToSft) status += " Пример добавлен в quality_feedback_sft.jsonl.";
            else if (rating == "dislike" && correction.Length == 0)
                status += " Для SFT понадобится исправленный вариант.";
            SetTrainingInfo(status + " Global step " + savedStep.ToString("N0"), rating == "dislike" ? Red : Green);
            AppendConsole(
                "QUALITY_REVIEW_SAVED: step " + savedStep.ToString(CultureInfo.InvariantCulture)
                + ", rating=" + rating + (addedToSft ? ", SFT example added" : ""),
                Green);
        }

        private void SaveChatCandyFeedback()
        {
            if (chatCandyButton == null || !chatCandyButton.Enabled ||
                String.IsNullOrWhiteSpace(lastChatPrompt) || String.IsNullOrWhiteSpace(lastChatAnswer))
                return;

            string profile = model100m ? "FULL_100M" : (fullMode ? "FULL_50M" : "POCKET_50M");
            string createdUtc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
            string feedbackPath = Path.Combine(baseDir, "quality_feedback.jsonl");
            string feedbackRecord = "{"
                + "\"schema\":\"vertyshka-chat-feedback-v1\","
                + "\"created_utc\":\"" + EscapeQualityJson(createdUtc) + "\","
                + "\"model\":\"" + EscapeQualityJson(profile) + "\","
                + "\"global_step\":" + lastGlobalStep.ToString(CultureInfo.InvariantCulture) + ","
                + "\"rating\":\"correct\","
                + "\"prompt\":\"" + EscapeQualityJson(lastChatPrompt) + "\","
                + "\"answer\":\"" + EscapeQualityJson(lastChatAnswer) + "\","
                + "\"correction\":\"\""
                + "}";

            try
            {
                AppendQualityJsonLine(feedbackPath, feedbackRecord);
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Не удалось сохранить конфетку. Ответ не был помечен как проверенный.\r\n" + ex.Message,
                    "Оценка ответа",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }

            bool addedToSft = false;
            try
            {
                string sftPath = Path.Combine(baseDir, "quality_feedback_sft.jsonl");
                string sftRecord = "{\"messages\":["
                    + "{\"role\":\"user\",\"content\":\"" + EscapeQualityJson(lastChatPrompt) + "\"},"
                    + "{\"role\":\"assistant\",\"content\":\"" + EscapeQualityJson(lastChatAnswer) + "\"}"
                    + "]}";
                AppendQualityJsonLine(sftPath, sftRecord);
                addedToSft = true;
            }
            catch (Exception ex)
            {
                AppendConsole("Конфетка сохранена, но SFT-пример не добавлен: " + ex.Message, Red);
            }

            chatCandyButton.Enabled = false;
            chatCandyButton.Text = "🍬 Конфетка принята";
            chatFeedbackStatus.Text = addedToSft
                ? "Оценка сохранена; SFT-пара готова в quality_feedback_sft.jsonl."
                : "Оценка сохранена в quality_feedback.jsonl.";
            AppendConsole("CHAT_CANDY_SAVED: rating=correct" + (addedToSft ? ", SFT example added" : ""), Green);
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
                "rus_corpus.txt", "rust_corpus.txt", "agent_corpus.txt",
                "math_corpus.txt", "eng_corpus.txt", "tokens_v6.txt",
                "vocab_v6.txt", "sft.jsonl", "memory.txt"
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
                    ? "100M checkpoint не найден. Новая модель будет создана после подготовки MorphBPE v6."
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

        private string GetEmbeddedBuildCommit()
        {
            try
            {
                using (Stream resource = Assembly.GetExecutingAssembly().GetManifestResourceStream("VertyshkaBuildInfo"))
                {
                    if (resource == null) return "";
                    using (StreamReader reader = new StreamReader(resource, Encoding.ASCII))
                    {
                        string info = reader.ReadToEnd();
                        Match match = Regex.Match(info, @"(?m)^sha=([0-9a-f]{40})\s*$", RegexOptions.IgnoreCase);
                        return match.Success ? match.Groups[1].Value : "";
                    }
                }
            }
            catch { return ""; }
        }

        private void CheckForApplicationUpdateAsync(bool showNoUpdate)
        {
            if (updateCheckRunning || closing || IsDisposed) return;

            int installedBuild = GetEmbeddedBuildNumber();
            string installedCommit = GetEmbeddedBuildCommit();
            string installedVersion = installedBuild > 0 ? "build " + installedBuild.ToString() : "локальная сборка";

            updateCheckRunning = true;
            UseWaitCursor = true;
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
                    request.Timeout = 15000;
                    request.ReadWriteTimeout = 15000;

                    string json;
                    using (var response = (System.Net.HttpWebResponse)request.GetResponse())
                    using (var reader = new StreamReader(response.GetResponseStream(), Encoding.UTF8))
                    {
                        json = reader.ReadToEnd();
                    }

                    Match tag = Regex.Match(json, "\"tag_name\"\\s*:\\s*\"windows-build-(\\d+)\"");
                    int availableBuild;
                    if (!tag.Success || !Int32.TryParse(tag.Groups[1].Value, out availableBuild))
                        throw new InvalidDataException("GitHub не вернул корректный номер стабильной Windows-сборки.");
                    Match releaseCommit = Regex.Match(json, "\"target_commitish\"\\s*:\\s*\"([0-9a-f]{40})\"");
                    bool sameCommit = releaseCommit.Success && installedCommit.Length == 40 &&
                        String.Equals(installedCommit, releaseCommit.Groups[1].Value, StringComparison.OrdinalIgnoreCase);
                    bool updateAvailable = installedBuild > 0 ? availableBuild > installedBuild : !sameCommit;

                    BeginInvoke((MethodInvoker)delegate
                    {
                        updateCheckRunning = false;
                        UseWaitCursor = false;
                        if (closing || IsDisposed) return;

                        if (!updateAvailable)
                        {
                            if (showNoUpdate)
                            {
                                MessageBox.Show(
                                    "Обновлений нет. У тебя установлена последняя версия (" + installedVersion + ").",
                                    "Vertyshka_AI обновлена",
                                    MessageBoxButtons.OK,
                                    MessageBoxIcon.Information
                                );
                            }
                            return;
                        }

                        DialogResult answer = MessageBox.Show(
                            "Доступно обновление Vertyshka_AI.\n\nУстановленная сборка: " + installedBuild.ToString() +
                            "\nНовая сборка: " + availableBuild.ToString() +
                            "\n\nСкачать установщик с GitHub и установить обновление? " +
                            "Checkpoint, корпуса, SFT, память и рабочая папка сохраняются.",
                            "Доступно обновление Vertyshka_AI",
                            MessageBoxButtons.YesNo,
                            MessageBoxIcon.Information
                        );
                        if (answer == DialogResult.Yes) StartApplicationUpdate(availableBuild);
                    });
                }
                catch (Exception ex)
                {
                    try
                    {
                        BeginInvoke((MethodInvoker)delegate
                        {
                            updateCheckRunning = false;
                            UseWaitCursor = false;
                            if (closing || IsDisposed) return;
                            MessageBox.Show(
                                "Не удалось проверить обновления GitHub. Проверь подключение к интернету и повтори попытку.\n\n" + ex.Message,
                                "Ошибка проверки обновлений",
                                MessageBoxButtons.OK,
                                MessageBoxIcon.Warning
                            );
                        });
                    }
                    catch
                    {
                        updateCheckRunning = false;
                    }
                }
            });
        }

        private void StartApplicationUpdate(int expectedBuild)
        {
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
                psi.Arguments = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File \"" +
                    updater + "\" -InstallDirectory \"" + baseDir + "\" -AppPid " +
                    Process.GetCurrentProcess().Id.ToString() + " -ExpectedBuild " + expectedBuild.ToString() + " -Mode 100M";
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                Process.Start(psi);

                MessageBox.Show(
                    "Приложение закроется, сохранит checkpoint и автоматически запустит установщик. Дальше вручную открывать или заменять файлы не потребуется.",
                    "Установка обновления",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information
                );
                Close();
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось запустить установщик обновления: " + ex.Message, "Обновление", MessageBoxButtons.OK, MessageBoxIcon.Error);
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
            if (qualityReviewPending) CompleteQualityReview("skipped");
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
