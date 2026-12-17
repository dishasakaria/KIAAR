SMARTCANE FIELD BASE STATION - FIXED GOOGLE VERSION

CURRENT HARDWARE/ENDPOINT
-------------------------
ESP32 IP: 192.168.137.235
Sensor endpoint: http://192.168.137.235/data
Camera: Logitech BRIO
Requested camera resolution: 3840x2160
Weather interval: 60 seconds
Camera interval: 10 minutes

WHY THE OLD CAMERA UPLOAD FAILED
--------------------------------
The old program used a Google service account to upload JPG files into
your normal "My Drive" folder named smartcane_images.

The Google API returned:
403 Forbidden
reason: storageQuotaExceeded
"Service Accounts do not have storage quota."

This is why the weather rows could upload to Sheets but the camera image
could not upload to the normal My Drive folder. The program did not have
a camera problem.

FIX
---
This version uses OAuth with your normal Google account for BOTH:
- Google Sheets
- Google Drive

The folder smartcane_images remains a normal My Drive folder.

ONE-TIME GOOGLE OAUTH SETUP
---------------------------
In Google Cloud Console for your smartcane-508913 project:

1. APIs & Services -> Library
2. Make sure Google Sheets API and Google Drive API are enabled.

3. APIs & Services -> OAuth consent screen
   Configure the app if Google asks.

4. APIs & Services -> Credentials
   Create Credentials -> OAuth client ID.
   Application type: Desktop app.

5. Download the OAuth client JSON.

6. Rename the downloaded file to:
   google_oauth_client.json

7. Put it at:
   C:\WeatherStation\google_oauth_client.json

DO NOT rename your service-account key to this file. It is a different
credential type.

FIRST RUN
---------
Double-click START_WEATHER_STATION.bat.

A browser window will open for Google authorization.
Sign in with the Google account that owns/accesses:
- smartcane_sensorvalues
- smartcane_images

After authorization, token.json is saved locally. Future runs normally
reuse that token.

GOOGLE SHEET
------------
Spreadsheet:
smartcane_sensorvalues

Spreadsheet ID:
14fQ0t7oCd0LsIFi7bbyjDzPiMRI1ih0hLAYTqUacckc

The program automatically finds the first worksheet/tab.

It creates/updates row 1 with:
Timestamp (UTC)
Temperature (°C)
Humidity (%)
Atmospheric Pressure (hPa)
PM2.5
Light
Wind Speed (m/s)
Vibration
UV
Raindrop

The ACEBOTT HTTP endpoint returns "alt", but the library actually puts
the PM2.5 value into that field. The Python code therefore stores it
under the correct sheet heading PM2.5.

GOOGLE DRIVE
------------
Folder:
smartcane_images

The program finds this folder by name in the authorized Google account
and uploads the camera JPGs there.

LOCAL STORAGE
-------------
C:\WeatherStation\smartcane.db
C:\WeatherStation\captures\YYYY\MM\DD\
C:\WeatherStation\logs\weather_station.log

OFFLINE BEHAVIOR
----------------
Weather data is first stored locally in SQLite.
Camera images are first saved locally.
If Google is unavailable, they stay queued and are retried later.

CAMERA
------
The code identifies "Logitech BRIO" by device name.
It requests 3840x2160 and logs the actual frame delivered by Windows.
It does not crop or upscale.
It checks whole-frame brightness and skips low-light captures.

TEST MODE
---------
Set TEST_MODE = True in config.py for one camera capture every 30 seconds.
Set it back to False for the normal 10-minute interval.

SECURITY
--------
Never put a Gmail password in the Python files.
Do not upload credentials JSON or token.json to GitHub.
