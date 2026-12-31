using System;
using System.Collections;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace GPTDesktop
{
    // Online data collection runs inside Vertyshka_AI.exe. It does not invoke Git,
    // Python, PowerShell, external downloaders, or shell commands.
    public sealed class OnlineLearningForm : Form
    {
        private const string HfDataset = "ZeroAgency/ru-instruct-conversation-v1";
        private const long MiB = 1024L * 1024L;
        private readonly string root;
        private readonly CheckedListBox githubSources;
        private readonly TextBox githubSearchQuery;
        private readonly Button githubSearchButton;
        private readonly CheckBox hfSft;
        private readonly CheckBox hfSftBig;
        private readonly CheckBox hfSftTasks;
        private readonly CheckBox hfSftD0rj;
        private readonly CheckBox autoRaw;
        private readonly CheckBox autoSft;
        private readonly CheckBox cleanupAfterTraining;
        private readonly NumericUpDown maxDataMb;
        private readonly NumericUpDown maxSftRows;
        private readonly NumericUpDown rawSteps;
        private readonly NumericUpDown sftSteps;
        private readonly TextBox logBox;
        private readonly Button startButton;
        private readonly Button stopButton;
        private Thread worker;
        private Thread searchWorker;
        private volatile bool stopRequested;
        private long totalNetworkBudgetRemaining;
        private SourceItem[] selectedSources = new SourceItem[0];
        private bool includeHfSft;
        private bool includeHfSftBig;
        private bool includeHfSftTasks;
        private bool includeHfSftD0rj;
        private int selectedRawLimitMb;
        private int selectedSftRowsLimit;
        private volatile bool completed;
        private volatile bool success;
        private volatile bool producedRussian;
        private volatile bool producedRust;
        private volatile bool producedSft;
        private string sftBackup;
        private readonly Dictionary<string, string> corpusBackups = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        private readonly List<string> corpusTargets = new List<string>();

        private sealed class SourceItem
        {
            public string Repo;
            public string Kind;
            public string License;
            public bool LicenseNeedsApproval;
            public bool LicenseApproved;
            public SourceItem(string repo, string kind, string license, bool needsApproval)
            {
                Repo = repo;
                Kind = kind;
                License = license;
                LicenseNeedsApproval = needsApproval;
            }
            public override string ToString()
            {
                return Repo + "  ·  " + (Kind == "rust" ? "Rust-код" : "русские тексты") +
                    "  ·  " + License + (LicenseNeedsApproval ? "  ⚠ требуется подтверждение лицензии" : "");
            }
        }

        private sealed class CorpusBuild
        {
            public string Target;
            public string Temp;
            public long MaxBytes;
            public long Bytes;
            public int Files;
            public StreamWriter Writer;
            public readonly HashSet<string> Hashes = new HashSet<string>(StringComparer.Ordinal);
        }

        public bool AutoStartRaw { get; private set; }
        public bool AutoStartSft { get; private set; }
        public bool CleanupAfterTraining { get { return cleanupAfterTraining.Checked; } }
        public int RawTrainingSteps { get { return Decimal.ToInt32(rawSteps.Value); } }
        public int SftTrainingSteps { get { return Decimal.ToInt32(sftSteps.Value); } }
        public string SftFileName { get { return "sft_online.jsonl"; } }
        public string SftTargetPath { get { return Path.Combine(root, SftFileName); } }
        public string SftBackupPath { get { return sftBackup; } }
        public IList<string> CorpusTargetPaths { get { return corpusTargets.AsReadOnly(); } }
        public IDictionary<string, string> CorpusBackupPaths
        {
            get { return new Dictionary<string, string>(corpusBackups, StringComparer.OrdinalIgnoreCase); }
        }
        public bool ProducedSft { get { return producedSft; } }

        public OnlineLearningForm(string applicationDirectory)
        {
            root = Path.GetFullPath(applicationDirectory);
            try { ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12; } catch { }
            Text = "Vertyshka_AI — интернет и обучение";
            StartPosition = FormStartPosition.CenterParent;
            Size = new Size(920, 740);
            MinimumSize = new Size(780, 620);
            BackColor = Color.FromArgb(13, 17, 24);
            ForeColor = Color.FromArgb(235, 240, 247);
            Font = new Font("Segoe UI", 9F);

            var layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.Padding = new Padding(16);
            layout.ColumnCount = 1;
            layout.RowCount = 6;
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 72));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 48));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 196));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 58));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 48));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 52));
            Controls.Add(layout);

            var header = new Panel();
            header.Dock = DockStyle.Fill;
            var title = MakeLabel("ONLINE DATA MANAGER", 16F, FontStyle.Bold, Color.FromArgb(91, 156, 245));
            title.Location = new Point(2, 0);
            title.AutoSize = true;
            header.Controls.Add(title);
            var subtitle = MakeLabel("Сбор данных внутри Vertyshka_AI.exe · без Python, Git и внешних скриптов", 9F, FontStyle.Regular, Color.FromArgb(147, 161, 181));
            subtitle.Location = new Point(4, 36);
            subtitle.AutoSize = true;
            header.Controls.Add(subtitle);
            layout.Controls.Add(header, 0, 0);

            var sourceCard = MakeCard();
            sourceCard.Dock = DockStyle.Fill;
            var sourceTitle = MakeLabel("Источники GitHub", 11F, FontStyle.Bold, Color.FromArgb(235, 240, 247));
            sourceTitle.Location = new Point(14, 10);
            sourceTitle.AutoSize = true;
            sourceCard.Controls.Add(sourceTitle);
            githubSearchQuery = new TextBox();
            githubSearchQuery.Location = new Point(250, 7);
            githubSearchQuery.Size = new Size(360, 26);
            githubSearchQuery.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            githubSearchQuery.Text = "async runtime";
            githubSearchQuery.BackColor = Color.FromArgb(29, 39, 53);
            githubSearchQuery.ForeColor = Color.FromArgb(235, 240, 247);
            githubSearchQuery.BorderStyle = BorderStyle.FixedSingle;
            sourceCard.Controls.Add(githubSearchQuery);
            githubSearchButton = new Button();
            githubSearchButton.Text = "НАЙТИ РЕПОЗИТОРИИ";
            githubSearchButton.Location = new Point(620, 5);
            githubSearchButton.Size = new Size(205, 30);
            githubSearchButton.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            githubSearchButton.Click += SearchGithubButtonClick;
            sourceCard.Controls.Add(githubSearchButton);
            githubSources = new CheckedListBox();
            githubSources.Location = new Point(14, 38);
            githubSources.Size = new Size(830, 150);
            githubSources.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            githubSources.CheckOnClick = true;
            githubSources.BorderStyle = BorderStyle.FixedSingle;
            githubSources.BackColor = Color.FromArgb(29, 39, 53);
            githubSources.ForeColor = Color.FromArgb(235, 240, 247);
            githubSources.Items.Add(new SourceItem("tokio-rs/tokio", "rust", "MIT", false), true);
            githubSources.Items.Add(new SourceItem("serde-rs/serde", "rust", "MIT OR Apache-2.0", false), true);
            githubSources.Items.Add(new SourceItem("BurntSushi/ripgrep", "rust", "MIT OR UNLICENSE", false), true);
            githubSources.Items.Add(new SourceItem("clap-rs/clap", "rust", "MIT OR Apache-2.0", false), true);
            githubSources.Items.Add(new SourceItem("TheAlgorithms/Rust", "rust", "MIT", false), true);
            githubSources.Items.Add(new SourceItem("d0rj/RusLit", "rus", "Public Domain по README; подтвердить перед загрузкой", true), false);
            sourceCard.Controls.Add(githubSources);
            layout.Controls.Add(sourceCard, 0, 1);

            var options = MakeCard();
            options.Dock = DockStyle.Fill;
            var optionsTitle = MakeLabel("Hugging Face и параметры", 11F, FontStyle.Bold, Color.FromArgb(235, 240, 247));
            optionsTitle.Location = new Point(14, 10);
            optionsTitle.AutoSize = true;
            options.Controls.Add(optionsTitle);

            hfSft = new CheckBox();
            hfSft.Text = "Скачать русскоязычные диалоги для SFT: " + HfDataset;
            hfSft.Checked = true;
            hfSft.AutoSize = true;
            hfSft.ForeColor = Color.FromArgb(235, 240, 247);
            hfSft.Location = new Point(14, 40);
            options.Controls.Add(hfSft);

            hfSftBig = new CheckBox();
            hfSftBig.Text = "Большой русский диалоговый корпус: ZeroAgency/ru-big-russian-dataset";
            hfSftBig.Checked = false;
            hfSftBig.AutoSize = true;
            hfSftBig.ForeColor = Color.FromArgb(235, 240, 247);
            hfSftBig.Location = new Point(14, 64);
            options.Controls.Add(hfSftBig);

            hfSftTasks = new CheckBox();
            hfSftTasks.Text = "Русские задачи и диалоги: ZeroAgency/ru-tasks-conversation";
            hfSftTasks.Checked = false;
            hfSftTasks.AutoSize = true;
            hfSftTasks.ForeColor = Color.FromArgb(235, 240, 247);
            hfSftTasks.Location = new Point(14, 88);
            options.Controls.Add(hfSftTasks);

            hfSftD0rj = new CheckBox();
            hfSftD0rj.Text = "Русские инструкции и код: d0rj/ru-instruct (Apache-2.0)";
            hfSftD0rj.Checked = false;
            hfSftD0rj.AutoSize = true;
            hfSftD0rj.ForeColor = Color.FromArgb(235, 240, 247);
            hfSftD0rj.Location = new Point(14, 112);
            options.Controls.Add(hfSftD0rj);

            options.Controls.Add(MakeLabel("Лимит raw-данных (МБ):", 9F, FontStyle.Regular, Color.FromArgb(147, 161, 181)).WithLocation(14, 154));
            maxDataMb = MakeNumber(300, 10, 450);
            maxDataMb.Location = new Point(180, 150);
            maxDataMb.Width = 100;
            options.Controls.Add(maxDataMb);

            options.Controls.Add(MakeLabel("Строк SFT на источник:", 9F, FontStyle.Regular, Color.FromArgb(147, 161, 181)).WithLocation(310, 154));
            maxSftRows = MakeNumber(3000, 100, 20000);
            maxSftRows.Location = new Point(460, 150);
            maxSftRows.Width = 110;
            options.Controls.Add(maxSftRows);

            options.Controls.Add(MakeLabel("До 20 000 строк на источник; общий SFT-файл ограничен 450 МиБ.", 8.5F, FontStyle.Regular, Color.FromArgb(147, 161, 181)).WithLocation(14, 178));
            layout.Controls.Add(options, 0, 2);

            var actions = MakeCard();
            actions.Dock = DockStyle.Fill;
            autoRaw = new CheckBox();
            autoRaw.Text = "После загрузки запустить pretraining";
            autoRaw.AutoSize = true;
            autoRaw.ForeColor = Color.FromArgb(235, 240, 247);
            autoRaw.Location = new Point(12, 12);
            actions.Controls.Add(autoRaw);

            autoSft = new CheckBox();
            autoSft.Text = "После raw запустить SFT (или только SFT, если raw выключен)";
            autoSft.AutoSize = true;
            autoSft.ForeColor = Color.FromArgb(235, 240, 247);
            autoSft.Location = new Point(12, 34);
            actions.Controls.Add(autoSft);

            cleanupAfterTraining = new CheckBox();
            cleanupAfterTraining.Text = "После завершения обучения удалить новые корпуса и восстановить прежние файлы";
            cleanupAfterTraining.Checked = true;
            cleanupAfterTraining.AutoSize = true;
            cleanupAfterTraining.ForeColor = Color.FromArgb(147, 161, 181);
            cleanupAfterTraining.Location = new Point(420, 12);
            actions.Controls.Add(cleanupAfterTraining);

            actions.Controls.Add(MakeLabel("Raw steps:", 8.5F, FontStyle.Regular, Color.FromArgb(147, 161, 181)).WithLocation(420, 38));
            rawSteps = MakeNumber(5000, 1, 10000000);
            rawSteps.Location = new Point(490, 34);
            rawSteps.Width = 95;
            actions.Controls.Add(rawSteps);

            actions.Controls.Add(MakeLabel("SFT steps:", 8.5F, FontStyle.Regular, Color.FromArgb(147, 161, 181)).WithLocation(600, 38));
            sftSteps = MakeNumber(1000, 1, 10000000);
            sftSteps.Location = new Point(670, 34);
            sftSteps.Width = 95;
            actions.Controls.Add(sftSteps);
            layout.Controls.Add(actions, 0, 3);

            logBox = new TextBox();
            logBox.Dock = DockStyle.Fill;
            logBox.Multiline = true;
            logBox.ReadOnly = true;
            logBox.ScrollBars = ScrollBars.Vertical;
            logBox.BackColor = Color.FromArgb(17, 23, 32);
            logBox.ForeColor = Color.FromArgb(220, 229, 240);
            logBox.BorderStyle = BorderStyle.FixedSingle;
            logBox.Font = new Font("Consolas", 9F);
            layout.Controls.Add(logBox, 0, 5);

            var footer = new Panel();
            footer.Dock = DockStyle.Bottom;
            footer.Height = 48;
            footer.BackColor = Color.Transparent;
            startButton = new Button();
            startButton.Text = "СКАЧАТЬ И ПОДГОТОВИТЬ";
            startButton.Width = 230;
            startButton.Height = 36;
            startButton.Location = new Point(0, 5);
            startButton.Click += StartOrClose;
            footer.Controls.Add(startButton);
            stopButton = new Button();
            stopButton.Text = "ОСТАНОВИТЬ";
            stopButton.Width = 130;
            stopButton.Height = 36;
            stopButton.Location = new Point(240, 5);
            stopButton.Enabled = false;
            stopButton.Click += delegate { stopRequested = true; AddLog("Получен запрос остановки. Текущий сетевой запрос завершится по тайм-ауту, новые источники запускаться не будут."); };
            footer.Controls.Add(stopButton);
            layout.Controls.Add(footer, 0, 4);
            logBox.BringToFront();

            FormClosing += delegate(object sender, FormClosingEventArgs e)
            {
                if ((worker != null && worker.IsAlive) || (searchWorker != null && searchWorker.IsAlive))
                {
                    stopRequested = true;
                    e.Cancel = true;
                    AddLog("Закрытие отложено до безопасной остановки текущей операции.");
                }
                else if (completed)
                {
                    if (success)
                    {
                        AutoStartRaw = !stopRequested && autoRaw.Checked && (producedRussian || producedRust);
                        AutoStartSft = !stopRequested && autoSft.Checked && producedSft;
                    }
                    DialogResult = success ? DialogResult.OK : DialogResult.Cancel;
                }
            };
            AddLog("Можно выбрать встроенные источники или найти дополнительные Rust-репозитории GitHub. Скачанный код никогда не выполняется.");
            AddLog("Временные ZIP удаляются после обработки; checkpoint и словари приложения не изменяются.");
        }

        private Panel MakeCard()
        {
            var p = new Panel();
            p.BackColor = Color.FromArgb(23, 31, 43);
            p.Padding = new Padding(12);
            p.Margin = new Padding(0, 0, 0, 8);
            return p;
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

        private NumericUpDown MakeNumber(int value, int min, int max)
        {
            var n = new NumericUpDown();
            n.Minimum = min;
            n.Maximum = max;
            n.Value = value;
            n.Width = 100;
            n.Font = new Font("Segoe UI", 9F);
            n.BackColor = Color.FromArgb(29, 39, 53);
            n.ForeColor = Color.FromArgb(235, 240, 247);
            n.BorderStyle = BorderStyle.FixedSingle;
            n.ThousandsSeparator = true;
            return n;
        }

        private void SearchGithubButtonClick(object sender, EventArgs e)
        {
            if ((searchWorker != null && searchWorker.IsAlive) || (worker != null && worker.IsAlive)) return;
            string query = githubSearchQuery.Text.Trim();
            if (query.Length == 0) query = "rust async";
            githubSearchButton.Enabled = false;
            startButton.Enabled = false;
            AddLog("Ищу Rust-репозитории на GitHub: " + query);
            totalNetworkBudgetRemaining = 20L * MiB;
            searchWorker = new Thread(delegate()
            {
                try
                {
                    string fullQuery = query + " language:Rust";
                    string url = "https://api.github.com/search/repositories?q=" + Uri.EscapeDataString(fullQuery) +
                        "&sort=stars&order=desc&per_page=20";
                    IDictionary<string, object> response = GetJson(url);
                    IList items = GetList(response, "items");
                    var found = new List<SourceItem>();
                    if (items != null)
                    {
                        foreach (object item in items)
                        {
                            IDictionary<string, object> repoInfo = item as IDictionary<string, object>;
                            if (repoInfo == null) continue;
                            string name = GetString(repoInfo, "full_name");
                            string language = GetString(repoInfo, "language");
                            if (String.IsNullOrEmpty(name) || !String.Equals(language, "Rust", StringComparison.OrdinalIgnoreCase)) continue;
                            IDictionary<string, object> licenseInfo = null;
                            object licenseValue;
                            if (repoInfo.TryGetValue("license", out licenseValue))
                                licenseInfo = licenseValue as IDictionary<string, object>;
                            string spdx = GetString(licenseInfo, "spdx_id");
                            if (String.IsNullOrEmpty(spdx) || spdx == "NOASSERTION" || spdx == "Other") continue;
                            found.Add(new SourceItem(name, "rust", spdx, !IsPermissiveLicense(spdx)));
                        }
                    }
                    LogSafe("GitHub: найдено репозиториев с определённой SPDX-лицензией: " + found.Count.ToString("N0") + ".");
                    if (found.Count == 0) LogSafe("Подходящих результатов нет. Измени поисковую фразу.");
                    try
                    {
                        BeginInvoke((MethodInvoker)delegate
                        {
                            int added = 0;
                            foreach (SourceItem candidate in found)
                            {
                                bool duplicate = false;
                                foreach (object existing in githubSources.Items)
                                {
                                    SourceItem current = existing as SourceItem;
                                    if (current != null && String.Equals(current.Repo, candidate.Repo, StringComparison.OrdinalIgnoreCase))
                                    {
                                        duplicate = true;
                                        break;
                                    }
                                }
                                if (!duplicate)
                                {
                                    githubSources.Items.Add(candidate, false);
                                    added++;
                                }
                            }
                            AddLog("В список добавлено новых репозиториев: " + added.ToString("N0") + ". Отметь галочками те, которые разрешаешь скачать.");
                            githubSearchButton.Enabled = true;
                            startButton.Enabled = true;
                        });
                    }
                    catch { }
                }
                catch (Exception ex)
                {
                    LogSafe("Ошибка поиска GitHub: " + ex.Message);
                    try { BeginInvoke((MethodInvoker)delegate { githubSearchButton.Enabled = true; startButton.Enabled = true; }); } catch { }
                }
            });
            searchWorker.IsBackground = true;
            searchWorker.Name = "Vertyshka GitHub search";
            searchWorker.Start();
        }

        private bool IsPermissiveLicense(string spdx)
        {
            string value = (spdx ?? "").Trim().ToUpperInvariant();
            return value == "MIT" || value == "APACHE-2.0" || value == "BSD-2-CLAUSE" ||
                value == "BSD-3-CLAUSE" || value == "ISC" || value == "UNLICENSE" ||
                value == "CC0-1.0" || value == "ZLIB" || value == "0BSD" ||
                value == "BSL-1.0";
        }

        private void StartOrClose(object sender, EventArgs e)
        {
            if (searchWorker != null && searchWorker.IsAlive)
            {
                AddLog("Сначала дождись завершения поиска репозиториев.");
                return;
            }
            if (completed)
            {
                if (success)
                {
                    AutoStartRaw = !stopRequested && autoRaw.Checked && (producedRussian || producedRust);
                    AutoStartSft = !stopRequested && autoSft.Checked && producedSft;
                    DialogResult = DialogResult.OK;
                }
                else DialogResult = DialogResult.Cancel;
                Close();
                return;
            }
            if (worker != null && worker.IsAlive) return;
            stopRequested = false;
            selectedSources = new SourceItem[githubSources.CheckedItems.Count];
            bool needsLicenseApproval = false;
            for (int i = 0; i < githubSources.CheckedItems.Count; i++)
            {
                selectedSources[i] = githubSources.CheckedItems[i] as SourceItem;
                if (selectedSources[i] != null && selectedSources[i].LicenseNeedsApproval)
                    needsLicenseApproval = true;
            }
            if (needsLicenseApproval)
            {
                if (MessageBox.Show("Выбраны репозитории с лицензией, требующей отдельной проверки/подтверждения. Проверь условия использования исходного проекта и разрешаешь загрузку этих источников?",
                    "Проверка лицензий", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes)
                    return;
                foreach (SourceItem source in selectedSources)
                    if (source != null && source.LicenseNeedsApproval) source.LicenseApproved = true;
            }
            includeHfSft = hfSft.Checked;
            includeHfSftBig = hfSftBig.Checked;
            includeHfSftTasks = hfSftTasks.Checked;
            includeHfSftD0rj = hfSftD0rj.Checked;
            selectedRawLimitMb = Decimal.ToInt32(maxDataMb.Value);
            selectedSftRowsLimit = Decimal.ToInt32(maxSftRows.Value);
            startButton.Enabled = false;
            githubSearchButton.Enabled = false;
            stopButton.Enabled = true;
            LogSafe("Запускаю сбор источников...");
            worker = new Thread(DoWork);
            worker.IsBackground = true;
            worker.Name = "Vertyshka online data";
            worker.Start();
        }

        private void DoWork()
        {
            string tempRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Vertyshka_AI", "online-staging", Guid.NewGuid().ToString("N"));
            CorpusBuild rus = null;
            CorpusBuild rust = null;
            string sftTemp = null;
            string manifestPath = Path.Combine(root, "online_sources_manifest.txt");
            try
            {
                Directory.CreateDirectory(tempRoot);
                int rawMb = selectedRawLimitMb;
                totalNetworkBudgetRemaining = (long)rawMb * MiB * 2L;
                LogSafe("Общий лимит всех сетевых загрузок на этот запуск: " + (totalNetworkBudgetRemaining / MiB).ToString("N0") + " МиБ.");
                bool hasRusSource = false;
                bool hasRustSource = false;
                foreach (SourceItem src in selectedSources)
                {
                    if (src == null) continue;
                    if (src.Kind == "rus") hasRusSource = true;
                    if (src.Kind == "rust") hasRustSource = true;
                }
                int selectedKinds = (hasRusSource ? 1 : 0) + (hasRustSource ? 1 : 0);
                long perCorpusLimit = Math.Max(5L * MiB, (long)rawMb * MiB / Math.Max(1, selectedKinds));
                if (perCorpusLimit > 450L * MiB) perCorpusLimit = 450L * MiB;

                long expectedStagingBytes = perCorpusLimit * selectedKinds +
                    (includeHfSft ? 450L * MiB : 0L) +
                    (selectedSources.Length > 0 ? Math.Min(200L * MiB, totalNetworkBudgetRemaining) : 0L) +
                    128L * MiB;
                string volumeRoot = Path.GetPathRoot(root);
                if (!String.IsNullOrEmpty(volumeRoot))
                {
                    DriveInfo volume = new DriveInfo(volumeRoot);
                    if (volume.IsReady && volume.AvailableFreeSpace < expectedStagingBytes)
                        throw new IOException("Недостаточно места на диске для безопасной загрузки и временных файлов. Нужно примерно " +
                            (expectedStagingBytes / MiB).ToString("N0") + " МиБ, свободно " +
                            (volume.AvailableFreeSpace / MiB).ToString("N0") + " МиБ.");
                }
                LogSafe("Проверка диска пройдена. Резерв свободного места: " + (expectedStagingBytes / MiB).ToString("N0") + " МиБ.");

                rus = CreateCorpusBuild(Path.Combine(root, "rus_corpus.txt"), tempRoot, perCorpusLimit);
                rust = CreateCorpusBuild(Path.Combine(root, "rust_corpus.txt"), tempRoot, perCorpusLimit);
                foreach (SourceItem source in selectedSources)
                {
                    if (stopRequested) break;
                    if (source == null) continue;
                    try
                    {
                        ProcessGithubSource(source, tempRoot, manifestPath,
                            source.Kind == "rus" ? rus : rust, 200L * MiB);
                    }
                    catch (Exception ex)
                    {
                        LogSafe("ОШИБКА GitHub " + source.Repo + ": " + ex.Message);
                    }
                }

                if (!stopRequested && (includeHfSft || includeHfSftBig || includeHfSftTasks || includeHfSftD0rj))
                {
                    sftTemp = Path.Combine(tempRoot, "sft_online.jsonl.tmp");
                    if (includeHfSft)
                    {
                        try { ProcessHuggingFaceSft("ZeroAgency/ru-instruct-conversation-v1", "mit", sftTemp, manifestPath, selectedSftRowsLimit); }
                        catch (Exception ex) { LogSafe("ОШИБКА Hugging Face (ru-instruct): " + ex.Message); }
                    }
                    if (!stopRequested && includeHfSftBig)
                    {
                        try { ProcessHuggingFaceSft("ZeroAgency/ru-big-russian-dataset", "mit", sftTemp, manifestPath, selectedSftRowsLimit); }
                        catch (Exception ex) { LogSafe("ОШИБКА Hugging Face (Big Russian): " + ex.Message); }
                    }
                    if (!stopRequested && includeHfSftTasks)
                    {
                        try { ProcessHuggingFaceSft("ZeroAgency/ru-tasks-conversation", "mit", sftTemp, manifestPath, selectedSftRowsLimit); }
                        catch (Exception ex) { LogSafe("ОШИБКА Hugging Face (Russian tasks): " + ex.Message); }
                    }
                    if (!stopRequested && includeHfSftD0rj)
                    {
                        try { ProcessHuggingFaceSft("d0rj/ru-instruct", "apache-2.0", sftTemp, manifestPath, selectedSftRowsLimit); }
                        catch (Exception ex) { LogSafe("ОШИБКА Hugging Face (d0rj/ru-instruct): " + ex.Message); }
                    }
                }

                CloseWriter(rus);
                CloseWriter(rust);
                if (stopRequested) LogSafe("Загрузка остановлена пользователем.");

                if (rus.Files > 0 && new FileInfo(rus.Temp).Length >= MiB)
                {
                    CommitCorpus(rus);
                    producedRussian = true;
                }
                else LogSafe("Русский корпус не заменён: нет минимум 1 МиБ пригодного нового текста.");

                if (rust.Files > 0 && new FileInfo(rust.Temp).Length >= MiB)
                {
                    CommitCorpus(rust);
                    producedRust = true;
                }
                else LogSafe("Rust-корпус не заменён: нет минимум 1 МиБ пригодного нового кода.");

                if (!String.IsNullOrEmpty(sftTemp) && File.Exists(sftTemp) && new FileInfo(sftTemp).Length > 1024)
                {
                    CommitSft(sftTemp);
                    producedSft = true;
                }
                success = producedRussian || producedRust || producedSft;
                if (success)
                    LogSafe("ПОДГОТОВКА ЗАВЕРШЕНА. Корпуса готовы; временные ZIP будут удалены.");
                else
                    LogSafe("Не получено пригодных данных. Существующие обучающие файлы не затронуты.");
            }
            catch (Exception ex)
            {
                LogSafe("КРИТИЧЕСКАЯ ОШИБКА: " + ex.Message);
            }
            finally
            {
                CloseWriter(rus);
                CloseWriter(rust);
                try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, true); } catch { }
                completed = true;
                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        startButton.Enabled = true;
                        githubSearchButton.Enabled = true;
                        startButton.Text = success ? "ГОТОВО — ЗАКРЫТЬ" : "ЗАКРЫТЬ";
                        stopButton.Enabled = false;
                        if (!success) LogSafe("Можно закрыть окно. Проверь журнал ошибок выше.");
                    });
                }
                catch { }
            }
        }

        private CorpusBuild CreateCorpusBuild(string target, string tempRoot, long maxBytes)
        {
            CorpusBuild build = new CorpusBuild();
            build.Target = target;
            build.Temp = Path.Combine(tempRoot, Path.GetFileName(target) + ".new");
            build.MaxBytes = maxBytes;
            build.Writer = new StreamWriter(new FileStream(build.Temp, FileMode.CreateNew, FileAccess.Write, FileShare.Read),
                new UTF8Encoding(false));
            return build;
        }

        private void CloseWriter(CorpusBuild build)
        {
            if (build == null || build.Writer == null) return;
            try { build.Writer.Flush(); build.Writer.Dispose(); } catch { }
            build.Writer = null;
        }

        private void ProcessGithubSource(SourceItem source, string tempRoot, string manifestPath, CorpusBuild output, long maxArchiveBytes)
        {
            if (output != null && output.Bytes >= output.MaxBytes)
            {
                LogSafe("Пропуск " + source.Repo + ": лимит корпуса для этого типа данных уже исчерпан.");
                return;
            }
            string api = "https://api.github.com/repos/" + source.Repo;
            IDictionary<string, object> metadata = GetJson(api);
            IDictionary<string, object> licenseInfo = null;
            object licenseValue;
            if (metadata.TryGetValue("license", out licenseValue))
                licenseInfo = licenseValue as IDictionary<string, object>;
            string actualLicense = GetString(licenseInfo, "spdx_id");
            if (String.IsNullOrEmpty(actualLicense) || actualLicense == "NOASSERTION" || actualLicense == "Other")
            {
                if (source.LicenseApproved)
                    actualLicense = "USER-APPROVED-DECLARATION";
                else
                {
                    LogSafe("Пропуск " + source.Repo + ": GitHub не сообщает SPDX-лицензию. Источник не загружается.");
                    return;
                }
            }
            if (!IsPermissiveLicense(actualLicense) && !source.LicenseApproved)
            {
                LogSafe("Пропуск " + source.Repo + ": лицензия " + actualLicense + " требует отдельного подтверждения.");
                return;
            }
            string branch = GetString(metadata, "default_branch");
            if (String.IsNullOrEmpty(branch)) branch = "main";
            string sha = "";
            try
            {
                IDictionary<string, object> commit = GetJson(api + "/commits/" + Uri.EscapeDataString(branch));
                sha = GetString(commit, "sha");
            }
            catch { }
            if (String.IsNullOrEmpty(sha))
            {
                LogSafe("Пропуск " + source.Repo + ": не удалось получить commit SHA, источник не загружается без фиксации версии.");
                return;
            }

            string manifestSourceId = source.Repo + "#limit=" + output.MaxBytes.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (!String.IsNullOrEmpty(sha) && ManifestContains(manifestPath, "github", manifestSourceId, sha))
            {
                LogSafe("Пропуск " + source.Repo + ": эта версия уже обработана (" + sha.Substring(0, Math.Min(8, sha.Length)) + ").");
                return;
            }

            string zipPath = Path.Combine(tempRoot, SafeName(source.Repo) + ".zip");
            string url = "https://codeload.github.com/" + source.Repo + "/zip/" + Uri.EscapeDataString(sha);
            if (totalNetworkBudgetRemaining <= 0) throw new InvalidDataException("Исчерпан общий лимит загрузки на этот запуск.");
            long currentArchiveLimit = Math.Min(maxArchiveBytes, totalNetworkBudgetRemaining);
            LogSafe("Скачиваю " + source.Repo + " (" + branch + "); остаток лимита: " +
                (totalNetworkBudgetRemaining / MiB).ToString("N0") + " МиБ...");
            DownloadLimited(url, zipPath, currentArchiveLimit);

            int before = output.Files;
            int visitedEntries = 0;
            long expandedCandidateBytes = 0;
            long maxExpandedCandidateBytes = Math.Min(1024L * MiB, output.MaxBytes * 3L);
            using (FileStream zipFile = File.OpenRead(zipPath))
            using (ZipArchive archive = new ZipArchive(zipFile, ZipArchiveMode.Read, false))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    if (stopRequested) break;
                    visitedEntries++;
                    if (visitedEntries > 100000)
                    {
                        LogSafe(source.Repo + ": достигнут лимит 100 000 ZIP-записей; оставшиеся записи пропущены.");
                        break;
                    }
                    if (String.IsNullOrEmpty(entry.Name)) continue;
                    string path = entry.FullName.Replace('\\', '/');
                    string ext = Path.GetExtension(entry.Name);
                    if (source.Kind == "rust")
                    {
                        if (!String.Equals(ext, ".rs", StringComparison.OrdinalIgnoreCase) || IsSkippedRustPath(path)) continue;
                        if (entry.Length > 200000) continue;
                        if (expandedCandidateBytes + entry.Length > maxExpandedCandidateBytes) break;
                        expandedCandidateBytes += entry.Length;
                        string text;
                        try { text = ReadZipText(entry, 220000); }
                        catch { continue; }
                        AddCorpusText(output, text, 200, false);
                        if (output.Bytes >= output.MaxBytes) break;
                    }
                    else
                    {
                        if (!String.Equals(ext, ".txt", StringComparison.OrdinalIgnoreCase)) continue;
                        if (entry.Length > 4L * MiB) continue;
                        if (expandedCandidateBytes + entry.Length > maxExpandedCandidateBytes) break;
                        expandedCandidateBytes += entry.Length;
                        string text;
                        try { text = ReadZipText(entry, 5L * MiB); }
                        catch { continue; }
                        AddCorpusText(output, text, 400, true);
                        if (output.Bytes >= output.MaxBytes) break;
                    }
                }
            }
            try { File.Delete(zipPath); } catch { }
            int added = output.Files - before;
            LogSafe(source.Repo + ": добавлено файлов — " + added.ToString("N0") + ", всего в корпусе — " +
                output.Bytes.ToString("N0") + " байт.");
            if (!stopRequested && added > 0)
                AppendManifest(manifestPath, "github", manifestSourceId, sha, actualLicense);
            else if (stopRequested && added > 0)
                LogSafe("Источник " + source.Repo + " обработан частично из-за остановки; manifest не обновлён.");
        }

        private bool IsSkippedRustPath(string path)
        {
            string p = "/" + path.ToLowerInvariant() + "/";
            string[] blocked = { "/.git/", "/target/", "/tests/", "/test/", "/fixtures/", "/vendor/",
                "/node_modules/", "/.github/", "/.idea/", "/.vscode/", "/benches/" };
            foreach (string part in blocked) if (p.Contains(part)) return true;
            return false;
        }

        private string ReadZipText(ZipArchiveEntry entry, long maxBytes)
        {
            using (Stream stream = entry.Open())
            using (MemoryStream memory = new MemoryStream())
            {
                byte[] buffer = new byte[8192];
                int n;
                long total = 0;
                while ((n = stream.Read(buffer, 0, buffer.Length)) > 0)
                {
                    total += n;
                    if (total > maxBytes) throw new InvalidDataException("Файл архива превысил лимит чтения.");
                    memory.Write(buffer, 0, n);
                }
                return new UTF8Encoding(false, true).GetString(memory.ToArray());
            }
        }

        private void AddCorpusText(CorpusBuild output, string text, int minChars, bool russian)
        {
            if (output == null || output.Writer == null || String.IsNullOrWhiteSpace(text)) return;
            text = text.Replace("\0", "").Replace("\r\n", "\n").Replace('\r', '\n').Trim();
            if (text.Length < minChars || text.IndexOf("@generated", StringComparison.OrdinalIgnoreCase) >= 0) return;
            if (russian && !LooksRussian(text)) return;
            string digest = Sha256Text(text);
            if (!output.Hashes.Add(digest)) return;
            byte[] data = Encoding.UTF8.GetBytes(text + "\n\n");
            if (output.Bytes + data.Length > output.MaxBytes) return;
            output.Writer.Write(text);
            output.Writer.Write("\n\n");
            output.Bytes += data.Length;
            output.Files++;
        }

        private bool LooksRussian(string value)
        {
            int letters = 0;
            int cyrillic = 0;
            foreach (char ch in value)
            {
                if (Char.IsLetter(ch))
                {
                    letters++;
                    if ((ch >= '\u0400' && ch <= '\u04FF') || (ch >= '\u0500' && ch <= '\u052F')) cyrillic++;
                }
            }
            return letters >= 20 && cyrillic >= 20 && cyrillic * 100 >= letters * 8;
        }

        private void ProcessHuggingFaceSft(string datasetId, string expectedLicense, string outputPath, string manifestPath, int maxRows)
        {
            string apiBase = "https://huggingface.co/api/datasets/" + datasetId;
            string revision = "";
            string actualLicense = "";
            IDictionary<string, object> info = GetJson(apiBase);
            object cardValue;
            IDictionary<string, object> cardData = info.TryGetValue("cardData", out cardValue) ? cardValue as IDictionary<string, object> : null;
            actualLicense = GetString(cardData, "license").Trim().ToLowerInvariant();
            if (!String.Equals(actualLicense, expectedLicense, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Ожидалась лицензия " + expectedLicense + ", но API карточки сообщает '" + actualLicense + "'. Источник пропущен.");
            revision = GetString(info, "sha");
            if (String.IsNullOrEmpty(revision))
                throw new InvalidDataException("Hugging Face не вернул SHA ревизии датасета; загрузка без фиксации версии запрещена.");
            string manifestDatasetId = datasetId + "#rows=" + maxRows.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (!String.IsNullOrEmpty(revision) && ManifestContains(manifestPath, "hf", manifestDatasetId, revision))
            {
                LogSafe("Пропуск Hugging Face: эта ревизия SFT уже загружалась (" + revision.Substring(0, Math.Min(8, revision.Length)) + ").");
                return;
            }

            string config = "default";
            string split = "train";
            try
            {
                string splitUrl = "https://datasets-server.huggingface.co/splits?dataset=" + Uri.EscapeDataString(datasetId);
                IDictionary<string, object> splitResponse = GetJson(splitUrl);
                IList splits = GetList(splitResponse, "splits");
                if (splits != null && splits.Count > 0)
                {
                    bool found = false;
                    foreach (object item in splits)
                    {
                        IDictionary<string, object> entry = item as IDictionary<string, object>;
                        if (entry == null) continue;
                        string candidateSplit = GetString(entry, "split");
                        if (!String.Equals(candidateSplit, "train", StringComparison.OrdinalIgnoreCase)) continue;
                        config = GetString(entry, "config");
                        split = candidateSplit;
                        found = true;
                        break;
                    }
                    if (!found) throw new InvalidDataException("Dataset Viewer не сообщил split=train.");
                }
            }
            catch (Exception ex)
            {
                LogSafe("Не удалось определить конфигурацию Hugging Face; пробую default/train: " + ex.Message);
            }

            int offset = 0;
            int accepted = 0;
            bool outputAlreadyExisted = File.Exists(outputPath);
            long outputBytes = outputAlreadyExisted ? new FileInfo(outputPath).Length : 0L;
            const long maxSftBytes = 450L * MiB;
            using (StreamWriter writer = new StreamWriter(new FileStream(outputPath, FileMode.Append, FileAccess.Write, FileShare.Read), new UTF8Encoding(false)))
            {
                while (offset < maxRows && !stopRequested)
                {
                    int length = Math.Min(100, maxRows - offset);
                    string rowsUrl = "https://datasets-server.huggingface.co/rows?dataset=" +
                        Uri.EscapeDataString(datasetId) + "&config=" + Uri.EscapeDataString(config) +
                        "&split=" + Uri.EscapeDataString(split) + "&offset=" + offset.ToString() + "&length=" + length.ToString();
                    IDictionary<string, object> response = GetJson(rowsUrl);
                    IList rows = GetList(response, "rows");
                    if (rows == null || rows.Count == 0) break;
                    foreach (object rowObj in rows)
                    {
                        IDictionary<string, object> rowWrap = rowObj as IDictionary<string, object>;
                        if (rowWrap == null) continue;
                        IDictionary<string, object> row = rowWrap.ContainsKey("row") ? rowWrap["row"] as IDictionary<string, object> : rowWrap;
                        if (row == null) continue;
                        object conversationValue;
                        if (!row.TryGetValue("conversation", out conversationValue))
                            row.TryGetValue("conversations", out conversationValue);
                        string json = ConvertConversation(conversationValue);
                        if (json == null) continue;
                        long lineBytes = Encoding.UTF8.GetByteCount(json) + 1L;
                        if (lineBytes > 256L * 1024L) continue;
                        if (outputBytes + lineBytes > maxSftBytes)
                        {
                            LogSafe("Достигнут лимит SFT 450 МиБ; дальнейшие строки не загружаются.");
                            break;
                        }
                        writer.WriteLine(json);
                        outputBytes += lineBytes;
                        accepted++;
                    }
                    offset += rows.Count;
                    LogSafe("Hugging Face: просмотрено " + offset.ToString("N0") + " / " + maxRows.ToString("N0") +
                        ", принято диалогов: " + accepted.ToString("N0") + ", SFT: " + (outputBytes / MiB).ToString("N0") + " МиБ.");
                    if (outputBytes >= maxSftBytes || rows.Count < length) break;
                }
                writer.Flush();
            }
            if (accepted == 0)
            {
                if (!outputAlreadyExisted)
                {
                    try { if (File.Exists(outputPath) && new FileInfo(outputPath).Length == 0) File.Delete(outputPath); } catch { }
                }
                LogSafe(datasetId + ": не получено новых пригодных русскоязычных диалогов.");
                return;
            }
            if (!stopRequested)
                AppendManifest(manifestPath, "hf", manifestDatasetId, revision, actualLicense);
            else if (stopRequested)
                LogSafe("SFT-загрузка остановлена; частичная выборка не помечена как полностью обработанная.");
            LogSafe(datasetId + ": добавлено SFT-диалогов — " + accepted.ToString("N0") + ".");
        }

        private string ConvertConversation(object value)
        {
            IList conversation = value as IList;
            if (conversation == null) return null;
            var messages = new List<KeyValuePair<string, string>>();
            foreach (object item in conversation)
            {
                IDictionary<string, object> message = item as IDictionary<string, object>;
                if (message == null) continue;
                string role = GetString(message, "role").ToLowerInvariant();
                if (role != "user" && role != "assistant") continue;
                string content = GetString(message, "content");
                if (String.IsNullOrWhiteSpace(content) || content.Length > 32768) continue;
                content = content.Replace("\0", "").Trim();
                content = Regex.Replace(content, @"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", "[email redacted]", RegexOptions.IgnoreCase);
                content = Regex.Replace(content, @"(?<!\d)(?:\+?7|8)[\s().-]*\d{3}[\s().-]*\d{3}[\s().-]*\d{2}[\s().-]*\d{2}(?!\d)", "[phone redacted]");
                content = Regex.Replace(content, @"(?i)(паспорт|снилс|инн)\s*[:№]?\s*[0-9 -]{8,}", "$1 [redacted]");
                if (content.Length < 2) continue;
                if (messages.Count > 0 && messages[messages.Count - 1].Key == role)
                {
                    KeyValuePair<string, string> previous = messages[messages.Count - 1];
                    messages[messages.Count - 1] = new KeyValuePair<string, string>(role, previous.Value + "\n" + content);
                }
                else messages.Add(new KeyValuePair<string, string>(role, content));
            }
            if (messages.Count < 2 || messages[0].Key != "user" || messages[messages.Count - 1].Key != "assistant") return null;
            StringBuilder combined = new StringBuilder();
            foreach (KeyValuePair<string, string> m in messages) combined.Append(m.Value).Append('\n');
            if (!LooksRussian(combined.ToString())) return null;

            StringBuilder json = new StringBuilder();
            json.Append("{\"messages\":[");
            for (int i = 0; i < messages.Count; i++)
            {
                if (i > 0) json.Append(',');
                json.Append("{\"role\":\"").Append(messages[i].Key).Append("\",\"content\":\"")
                    .Append(JsonEscape(messages[i].Value)).Append("\"}");
            }
            json.Append("]}");
            return json.ToString();
        }

        private string JsonEscape(string value)
        {
            StringBuilder b = new StringBuilder(value.Length + 16);
            foreach (char c in value)
            {
                switch (c)
                {
                    case '"': b.Append("\\\""); break;
                    case '\\': b.Append("\\\\"); break;
                    case '\b': b.Append("\\b"); break;
                    case '\f': b.Append("\\f"); break;
                    case '\n': b.Append("\\n"); break;
                    case '\r': b.Append("\\r"); break;
                    case '\t': b.Append("\\t"); break;
                    default:
                        if (c < 32) b.Append("\\u").Append(((int)c).ToString("x4"));
                        else b.Append(c);
                        break;
                }
            }
            return b.ToString();
        }

        private void CommitCorpus(CorpusBuild build)
        {
            CloseWriter(build);
            if (!File.Exists(build.Temp)) return;
            string backup = null;
            if (File.Exists(build.Target))
            {
                backup = build.Target + ".online-backup-" + DateTime.Now.ToString("yyyyMMdd-HHmmss-fff");
                File.Move(build.Target, backup);
            }
            try
            {
                File.Move(build.Temp, build.Target);
            }
            catch
            {
                if (backup != null && !File.Exists(build.Target))
                {
                    try { File.Move(backup, build.Target); } catch { }
                }
                throw;
            }
            corpusBackups[build.Target] = backup;
            corpusTargets.Add(build.Target);
            LogSafe("Подготовлен " + Path.GetFileName(build.Target) + ": " + build.Bytes.ToString("N0") +
                " байт, файлов/документов: " + build.Files.ToString("N0") +
                (backup == null ? "" : ". Старый файл сохранён: " + Path.GetFileName(backup)));
        }

        private void CommitSft(string source)
        {
            string target = SftTargetPath;
            sftBackup = null;
            if (File.Exists(target))
            {
                sftBackup = target + ".online-backup-" + DateTime.Now.ToString("yyyyMMdd-HHmmss-fff");
                File.Move(target, sftBackup);
            }
            try { File.Move(source, target); }
            catch
            {
                if (sftBackup != null && !File.Exists(target))
                {
                    try { File.Move(sftBackup, target); } catch { }
                }
                throw;
            }
            LogSafe("Подготовлен sft_online.jsonl. Старый online-файл сохранён отдельно, если он существовал.");
        }

        private bool ManifestContains(string path, string type, string id, string revision)
        {
            try
            {
                if (!File.Exists(path)) return false;
                foreach (string line in File.ReadAllLines(path, Encoding.UTF8))
                {
                    string[] parts = line.Split('|');
                    if (parts.Length >= 4 && parts[0] == type && parts[1] == id && parts[2] == revision) return true;
                }
            }
            catch { }
            return false;
        }

        private void AppendManifest(string path, string type, string id, string revision, string license)
        {
            string safeLicense = (license ?? "").Replace('|', '/').Replace('\r', ' ').Replace('\n', ' ');
            string line = type + "|" + id + "|" + revision + "|" + safeLicense + "|" +
                DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ", System.Globalization.CultureInfo.InvariantCulture) + Environment.NewLine;
            File.AppendAllText(path, line, new UTF8Encoding(false));
        }

        private IDictionary<string, object> GetJson(string url)
        {
            string json = HttpGetString(url, 20L * MiB);
            var serializer = new JavaScriptSerializer();
            serializer.MaxJsonLength = 24 * 1024 * 1024;
            object parsed = serializer.DeserializeObject(json);
            IDictionary<string, object> map = parsed as IDictionary<string, object>;
            if (map == null) throw new InvalidDataException("Сервер вернул неожиданный JSON: " + url);
            object error;
            if (map.TryGetValue("error", out error) && error != null)
                throw new InvalidDataException("Удалённый источник сообщил: " + Convert.ToString(error));
            return map;
        }

        private string HttpGetString(string url, long maxBytes)
        {
            HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url);
            request.Method = "GET";
            request.UserAgent = "Vertyshka_AI-OnlineData/1.0";
            request.Accept = "application/json, application/octet-stream, */*";
            request.Timeout = 60000;
            request.ReadWriteTimeout = 60000;
            using (HttpWebResponse response = (HttpWebResponse)request.GetResponse())
            using (Stream stream = response.GetResponseStream())
            using (MemoryStream memory = new MemoryStream())
            {
                byte[] buffer = new byte[16384];
                int n;
                long total = 0;
                while ((n = stream.Read(buffer, 0, buffer.Length)) > 0)
                {
                    total += n;
                    if (total > maxBytes) throw new InvalidDataException("Ответ источника превысил ограничение по размеру.");
                    if (n > totalNetworkBudgetRemaining)
                        throw new InvalidDataException("Исчерпан общий лимит сетевой загрузки на этот запуск.");
                    totalNetworkBudgetRemaining -= n;
                    memory.Write(buffer, 0, n);
                }
                return Encoding.UTF8.GetString(memory.ToArray());
            }
        }

        private long DownloadLimited(string url, string target, long maxBytes)
        {
            HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url);
            request.Method = "GET";
            request.UserAgent = "Vertyshka_AI-OnlineData/1.0";
            request.Timeout = 60000;
            request.ReadWriteTimeout = 60000;
            using (HttpWebResponse response = (HttpWebResponse)request.GetResponse())
            using (Stream input = response.GetResponseStream())
            using (FileStream output = new FileStream(target, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                byte[] buffer = new byte[65536];
                int n;
                long total = 0;
                while ((n = input.Read(buffer, 0, buffer.Length)) > 0)
                {
                    if (stopRequested) throw new OperationCanceledException("Загрузка остановлена пользователем.");
                    total += n;
                    if (total > maxBytes) throw new InvalidDataException("ZIP-архив больше лимита " + (maxBytes / MiB).ToString() + " МиБ.");
                    if (n > totalNetworkBudgetRemaining)
                        throw new InvalidDataException("Исчерпан общий лимит сетевой загрузки на этот запуск.");
                    totalNetworkBudgetRemaining -= n;
                    output.Write(buffer, 0, n);
                }
                output.Flush();
                return total;
            }
        }

        private string GetString(IDictionary<string, object> map, string key)
        {
            object value;
            return map != null && map.TryGetValue(key, out value) && value != null ? Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture) : "";
        }

        private IList GetList(IDictionary<string, object> map, string key)
        {
            object value;
            return map != null && map.TryGetValue(key, out value) ? value as IList : null;
        }

        private string Sha256Text(string value)
        {
            using (SHA256 sha = SHA256.Create())
            {
                byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(value));
                StringBuilder hex = new StringBuilder(hash.Length * 2);
                foreach (byte b in hash) hex.Append(b.ToString("x2"));
                return hex.ToString();
            }
        }

        private string SafeName(string value)
        {
            return Regex.Replace(value, @"[^A-Za-z0-9._-]+", "_");
        }

        private void LogSafe(string message)
        {
            if (IsDisposed || !IsHandleCreated) return;
            try
            {
                if (InvokeRequired) BeginInvoke((MethodInvoker)delegate { AddLog(message); });
                else AddLog(message);
            }
            catch { }
        }

        private void AddLog(string message)
        {
            if (logBox == null || logBox.IsDisposed) return;
            logBox.AppendText("[" + DateTime.Now.ToString("HH:mm:ss") + "] " + message + Environment.NewLine);
        }
    }

    internal static class OnlineLearningControlExtensions
    {
        public static T WithLocation<T>(this T control, int x, int y) where T : Control
        {
            control.Location = new Point(x, y);
            return control;
        }
    }
}
