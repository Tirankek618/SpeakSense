Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference = 'Stop'
$portName = 'COM3'
$port = New-Object System.IO.Ports.SerialPort $portName,115200,None,8,one
$port.DtrEnable = $true
$port.WriteTimeout = 1000
$form = New-Object Windows.Forms.Form
$form.Text = 'SpeakSense | Embedded AI Live Demonstration'
$form.Size = New-Object Drawing.Size(1000,700)
$form.StartPosition = 'CenterScreen'
$form.BackColor = [Drawing.Color]::FromArgb(18,24,38)
$form.ForeColor = [Drawing.Color]::White
$form.WindowState = 'Maximized'
$form.Font = New-Object Drawing.Font('Segoe UI',16)
$layout = New-Object Windows.Forms.TableLayoutPanel
$layout.Dock = 'Fill'; $layout.ColumnCount = 1; $layout.RowCount = 6
$layout.Padding = New-Object Windows.Forms.Padding(30)
foreach($h in @(12,45,10,10,10,13)) { [void]$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent,$h))) }
$form.Controls.Add($layout)
function New-Label($message,$size) {
 $l = New-Object Windows.Forms.Label
 $l.Text=$message; $l.Dock='Fill'; $l.TextAlign='MiddleCenter'; $l.ForeColor=[Drawing.Color]::White
 $l.Font=New-Object Drawing.Font('Segoe UI',$size,[Drawing.FontStyle]::Bold)
 return $l
}
$title=New-Label 'SpeakSense | ESP32-S3 INT8 CNN' 26
$status=New-Label 'CONNECTING...' 36
$status.BackColor=[Drawing.Color]::DimGray
$score=New-Label 'Prediction score: --   |   Threshold: --' 19
$latency=New-Label 'CNN inference latency: --' 19
$count=New-Label 'Positive recordings: 0   |   Completed recordings: 0' 19
$button=New-Object Windows.Forms.Button
$button.Text='START RECORDING'; $button.Dock='Fill'; $button.Font=New-Object Drawing.Font('Segoe UI',22,[Drawing.FontStyle]::Bold)
$button.BackColor=[Drawing.Color]::White; $button.ForeColor=[Drawing.Color]::Black; $button.Enabled=$false
$layout.Controls.Add($title,0,0); $layout.Controls.Add($status,0,1); $layout.Controls.Add($score,0,2); $layout.Controls.Add($latency,0,3); $layout.Controls.Add($count,0,4); $layout.Controls.Add($button,0,5)
$script:threshold='--'; $script:lastScore='--'; $script:buffer=''; $script:positive=0; $script:total=0; $script:busy=$false; $script:counted=$false
function Set-State($message,$color) { $status.Text=$message; $status.BackColor=[Drawing.Color]::FromName($color) }
$button.Add_Click({
 try {
  $script:busy=$true; $script:counted=$false; $button.Enabled=$false
  $script:lastScore='--'; $score.Text="Prediction score: --   |   Threshold: $script:threshold"; $latency.Text='CNN inference latency: --'
  Set-State 'GET READY...' 'SteelBlue'; $port.Write('S')
 } catch { Set-State 'SERIAL CONNECTION ERROR' 'DimGray'; $button.Enabled=$true; $script:busy=$false }
})
$timer=New-Object Windows.Forms.Timer
$timer.Interval=100
$timer.Add_Tick({
 try {
  if(!$port.IsOpen){return}
  $script:buffer += $port.ReadExisting()
  while(($i=$script:buffer.IndexOf("`n")) -ge 0){
   $line=$script:buffer.Substring(0,$i).Trim(); $script:buffer=$script:buffer.Substring($i+1)
   switch -Regex ($line) {
    'Send S to begin recording|Waiting for START command' { if(!$script:busy){$button.Enabled=$true}; break }
    'Recording begins|Next recording begins' { Set-State 'GET READY...' 'SteelBlue'; break }
    '^Recording\.\.\.' { Set-State 'LISTENING...' 'RoyalBlue'; break }
    '^Recording complete|^Extracting Log-Mel' { Set-State 'PROCESSING...' 'DarkOrange'; break }
    '^Prediction score:\s*(.+)' { $script:lastScore=$Matches[1]; $score.Text="Prediction score: $script:lastScore   |   Threshold: $script:threshold"; break }
    '^Classification threshold:\s*(.+)' { $script:threshold=$Matches[1]; $score.Text="Prediction score: $script:lastScore   |   Threshold: $script:threshold"; break }
    '^Predicted class:\s*([01])$' {
     if($Matches[1] -eq '1'){ Set-State 'TARGET WORD DETECTED' 'Firebrick' } else { Set-State 'NO TARGET WORD DETECTED' 'ForestGreen' }
     if(!$script:counted){$script:total++; if($Matches[1] -eq '1'){$script:positive++}; $script:counted=$true}
     $count.Text="Positive recordings: $script:positive   |   Completed recordings: $script:total"; break
    }
    '^CNN inference latency:\s*(.+)' { $latency.Text='CNN inference latency: '+$Matches[1]; break }
    '^Demonstration complete' { $script:busy=$false; $button.Enabled=$true; break }
    'Recording failed|Recording timeout|Microphone initialization failed|Inference failed' { Set-State 'TEST FAILED - TRY AGAIN' 'DimGray'; $script:busy=$false; $button.Enabled=$true; break }
   }
  }
 } catch { $timer.Stop(); Set-State 'SERIAL CONNECTION LOST' 'DimGray'; $button.Enabled=$false }
})
$form.Add_Shown({
 try { $port.Open(); Set-State 'READY TO RECORD' 'DimGray'; $button.Enabled=$true; $timer.Start() }
 catch { Set-State 'CANNOT OPEN COM3' 'DimGray'; [void][Windows.Forms.MessageBox]::Show('Close Arduino Serial Monitor and check the COM port. Then restart this dashboard.','SpeakSense') }
})
$form.Add_FormClosed({$timer.Stop(); if($port.IsOpen){$port.Close()}; $port.Dispose()})
[void]$form.ShowDialog()
