using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

namespace VoiceStudioLauncher
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(
                Path.DirectorySeparatorChar,
                Path.AltDirectorySeparatorChar
            );

            bool isCheckMode = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (string.Equals(args[i], "--check", StringComparison.OrdinalIgnoreCase))
                {
                    isCheckMode = true;
                    break;
                }
            }

            string pythonRel = isCheckMode
                ? Path.Combine("env", "Scripts", "python.exe")
                : Path.Combine("env", "Scripts", "pythonw.exe");
            string pythonPath = Path.Combine(baseDir, pythonRel);
            string appPath = Path.Combine(baseDir, "app.py");

            if (!File.Exists(pythonPath))
            {
                MessageBox.Show(
                    "找不到 Python 运行环境：\n" + pythonPath,
                    "声线工作台启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            if (!File.Exists(appPath))
            {
                MessageBox.Show(
                    "找不到主程序入口：\n" + appPath,
                    "声线工作台启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            EnsurePortablePyvenv(baseDir);

            var argBuilder = new StringBuilder();
            argBuilder.Append(QuoteArg(appPath));
            for (int i = 0; i < args.Length; i++)
            {
                argBuilder.Append(' ');
                argBuilder.Append(QuoteArg(args[i]));
            }

            var psi = new ProcessStartInfo
            {
                FileName = pythonPath,
                Arguments = argBuilder.ToString(),
                WorkingDirectory = baseDir,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            if (isCheckMode)
            {
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
            }

            try
            {
                if (isCheckMode)
                {
                    using (var proc = new Process { StartInfo = psi })
                    {
                        proc.OutputDataReceived += (sender, e) =>
                        {
                            if (e.Data != null)
                            {
                                Console.Out.WriteLine(e.Data);
                            }
                        };
                        proc.ErrorDataReceived += (sender, e) =>
                        {
                            if (e.Data != null)
                            {
                                Console.Error.WriteLine(e.Data);
                            }
                        };

                        if (!proc.Start())
                        {
                            MessageBox.Show(
                                "无法启动声线工作台进程。",
                                "声线工作台启动失败",
                                MessageBoxButtons.OK,
                                MessageBoxIcon.Error
                            );
                            return 1;
                        }

                        proc.BeginOutputReadLine();
                        proc.BeginErrorReadLine();
                        proc.WaitForExit();
                        Console.Out.Flush();
                        Console.Error.Flush();
                        return proc.ExitCode;
                    }
                }

                Process guiProc = Process.Start(psi);
                if (guiProc == null)
                {
                    MessageBox.Show(
                        "无法启动声线工作台进程。",
                        "声线工作台启动失败",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "启动声线工作台时发生异常：\n" + ex.Message,
                    "声线工作台启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }

        private static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg))
            {
                return "\"\"";
            }

            bool needsQuotes = false;
            for (int i = 0; i < arg.Length; i++)
            {
                char c = arg[i];
                if (char.IsWhiteSpace(c) || c == '"')
                {
                    needsQuotes = true;
                    break;
                }
            }

            if (!needsQuotes)
            {
                return arg;
            }

            var sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            for (int i = 0; i < arg.Length; i++)
            {
                char c = arg[i];
                if (c == '\\')
                {
                    backslashes++;
                }
                else if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(c);
                }
            }

            if (backslashes > 0)
            {
                sb.Append('\\', backslashes * 2);
            }

            sb.Append('"');
            return sb.ToString();
        }

        private static void EnsurePortablePyvenv(string baseDir)
        {
            try
            {
                string cfgPath = Path.Combine(baseDir, "env", "pyvenv.cfg");
                string pyRoot = Path.Combine(baseDir, "python");
                if (!File.Exists(cfgPath) || !Directory.Exists(pyRoot))
                {
                    return;
                }
                string pyHome = null;
                foreach (string sub in Directory.GetDirectories(pyRoot))
                {
                    if (File.Exists(Path.Combine(sub, "python.exe")))
                    {
                        pyHome = sub;
                        break;
                    }
                }
                if (string.IsNullOrEmpty(pyHome))
                {
                    return;
                }
                string[] lines = File.ReadAllLines(cfgPath, Encoding.UTF8);
                bool changed = false;
                string expected = "home = " + pyHome;
                for (int i = 0; i < lines.Length; i++)
                {
                    if (lines[i].TrimStart().StartsWith("home", StringComparison.OrdinalIgnoreCase)
                        && lines[i].IndexOf('=') >= 0)
                    {
                        if (!string.Equals(lines[i].Trim(), expected, StringComparison.OrdinalIgnoreCase))
                        {
                            lines[i] = expected;
                            changed = true;
                        }
                        break;
                    }
                }
                if (changed)
                {
                    File.WriteAllLines(cfgPath, lines, new UTF8Encoding(false));
                }
            }
            catch
            {
                // Best-effort portability fix; continue launching even if pyvenv.cfg is read-only
            }
        }
    }
}
