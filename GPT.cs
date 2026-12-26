using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Windows.Forms;

// Окно для train.py / auto.py. Одновременно идёт только одна задача.
public class App : Form
{
    readonly string dir = AppDomain.CurrentDomain.BaseDirectory;
    readonly RichTextBox log = new RichTextBox();
    readonly TextBox input = new TextBox();
    readonly Label status = new Label();
    readonly Button stop = new Button();
    readonly FlowLayoutPanel bar = new FlowLayoutPanel();
    readonly Button send = new Button();
    Process job;
    bool stopping, closeWhenDone;

    string Flag { get { return Path.Combine(dir, "stop.flag"); } }

    App()
    {
        Text = "Моя GPT";
        Size = new Size(960, 680);
        MinimumSize = new Size(700, 450);
        Font = new Font("Segoe UI", 10F);
        StartPosition = FormStartPosition.CenterScreen;

        log.Dock = DockStyle.Fill;
        log.ReadOnly = true;
        log.Font = new Font("Consolas", 10F);
        log.BackColor = Color.FromArgb(22, 24, 28);
        log.ForeColor = Color.Gainsboro;

        bar.Dock = DockStyle.Top;
        bar.AutoSize = true;
        bar.Padding = new Padding(4);
        Add("Обучать", "train.py train");
        Add("Автомат", "auto.py");
        Add("Учить по ссылкам", "learn_links.py");
        Add("Скачать данные", "prepare_data.py");
        Add("Экспорт на телефон", "train.py export");
        stop.Text = "Стоп";
        stop.AutoSize = true;
        stop.Enabled = false;
        stop.Click += delegate { Stop(); };
        bar.Controls.Add(stop);

        var bottom = new Panel();
        bottom.Dock = DockStyle.Bottom;
        bottom.Height = 34;
        input.Dock = DockStyle.Fill;
        send.Text = "Спросить";
        send.Dock = DockStyle.Right;
        send.Width = 110;
        send.Click += delegate { Ask(); };
        input.KeyDown += delegate(object s, KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Enter) { e.SuppressKeyPress = true; Ask(); }
        };
        bottom.Controls.Add(input);
        bottom.Controls.Add(send);

        status.Dock = DockStyle.Bottom;
        status.Height = 24;
        status.Text = "Готово. Напиши начало текста и нажми Enter, например: fn main() {";

        Controls.Add(log);
        Controls.Add(bar);
        Controls.Add(status);
        Controls.Add(bottom);
        FormClosing += OnClosingWindow;
    }

    void Add(string title, string args)
    {
        var b = new Button();
        b.Text = title;
        b.AutoSize = true;
        b.Click += delegate { Run(args, title); };
        bar.Controls.Add(b);
    }

    void Ask()
    {
        if (job != null || input.Text.Trim().Length == 0) return;
        File.WriteAllText(Path.Combine(dir, "prompt.txt"), input.Text, new UTF8Encoding(false));
        Write("\n> " + input.Text);
        input.Clear();
        Run("train.py gen --file", "Отвечаю (первые секунды загружается модель)");
    }

    void SetBusy(bool busy)
    {
        foreach (Control c in bar.Controls) c.Enabled = !busy;
        stop.Enabled = busy;
        send.Enabled = !busy;
    }

    ProcessStartInfo Info(string file, string args)
    {
        var p = new ProcessStartInfo(file, args);
        p.WorkingDirectory = dir;
        p.UseShellExecute = false;
        p.CreateNoWindow = true;
        p.RedirectStandardOutput = true;
        p.RedirectStandardError = true;
        p.StandardOutputEncoding = Encoding.UTF8;
        p.StandardErrorEncoding = Encoding.UTF8;
        p.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        p.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
        return p;
    }

    void Run(string args, string title)
    {
        if (job != null) return;
        string script = args.Split(' ')[0];
        if (!File.Exists(Path.Combine(dir, script))) { Write("Нет файла " + script + " рядом с GPT.exe"); return; }
        try
        {
            File.Delete(Flag);
            var p = new Process();
            p.StartInfo = Info("py", "-3.12 " + args);
            p.OutputDataReceived += delegate(object s, DataReceivedEventArgs e) { if (e.Data != null) Ui(delegate { Write(e.Data); }); };
            p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e) { if (e.Data != null) Ui(delegate { Write(e.Data); }); };
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            job = p;
            stopping = false;
            SetBusy(true);
            status.Text = title + "...";
            // WaitForExit в фоне дочитывает весь вывод до конца
            var t = new System.Threading.Thread(delegate()
            {
                p.WaitForExit();
                Ui(delegate { Done(p.ExitCode); });
            });
            t.IsBackground = true;
            t.Start();
        }
        catch (Exception ex) { Write("Не удалось запустить Python 3.12: " + ex.Message); }
    }

    void Done(int code)
    {
        job = null;
        SetBusy(false);
        status.Text = code == 0 ? "Готово." : "Задача завершилась с ошибкой, смотри текст выше.";
        if (closeWhenDone) Close();
    }

    // Первый раз: просим сохраниться и выйти. Второй раз: завершаем принудительно.
    void Stop()
    {
        if (job == null) return;
        if (!stopping)
        {
            stopping = true;
            File.WriteAllText(Flag, "stop");
            status.Text = "Останавливаю и сохраняю... (ещё раз «Стоп» завершит принудительно)";
            // скачивание и ответ нечего сохранять
            string a = job.StartInfo.Arguments;
            if (a.Contains("prepare_data") || a.Contains("learn_links") || a.Contains(" gen ") || a.Contains(" export")) Kill();
        }
        else if (MessageBox.Show("Завершить принудительно? Шаги после последнего сохранения пропадут.", "Моя GPT",
                 MessageBoxButtons.YesNo) == DialogResult.Yes) Kill();
    }

    void Kill()
    {
        if (job == null) return;
        try { Process.Start(Info("taskkill", "/T /F /PID " + job.Id)); }
        catch (Exception ex) { Write("Не удалось остановить: " + ex.Message); }
    }

    void OnClosingWindow(object sender, FormClosingEventArgs e)
    {
        if (job == null) return;
        e.Cancel = true;
        closeWhenDone = true;
        Stop();
    }

    void Write(string line)
    {
        if (log.TextLength > 300000) log.Clear();
        log.AppendText(line + "\n");
        log.ScrollToCaret();
    }

    void Ui(MethodInvoker action)
    {
        if (IsHandleCreated && !IsDisposed) BeginInvoke(action);
    }

    [STAThread]
    static void Main()
    {
        bool first;
        using (new System.Threading.Mutex(true, "MyGptWindow", out first))
        {
            if (!first) { MessageBox.Show("Окно уже открыто."); return; }
            Application.EnableVisualStyles();
            Application.Run(new App());
        }
    }
}
