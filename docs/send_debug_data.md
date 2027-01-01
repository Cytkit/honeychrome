---
layout: default
title: Debug Data
---
[Cytkit](https://cytkit.com) | [Honeychrome](https://honeychrome.cytkit.com/) 
---

# <img src="/src/honeychrome/view_components/assets/cytkit_web_logo.png" width="60"> Honeychrome

{% include menu.md %}

# Data and Privacy
Honeychrome does not collect personal data automatically. The only personal data we receive is what you choose to put in a report.

There is a "Send Debug Data" setting to choose whether to send debug information to the developers if Honeychrome produces errors or crashes. No personal information or user data is included. If this setting is on, the version number of Honeychrome and name of the operating system is also sent.

## How to opt-out:
We believe in user choice. You can disable debug data by unchecking "Send Debug Data" 
- on splash screen on first start up
- subsequently in menu Edit > App Configuration 

## Reports you choose to send
Right-click almost anything in Honeychrome, or open the Help menu, to report a problem or request a change. A report is sent only when you press Send, whether or not "Send Debug Data" is on. The form shows everything that goes with it:
- what you write, and the place in the app it is about
- the Honeychrome version, the operating system and the name of any running job
- recent warnings from the log, if ticked, with the user name in home-folder paths and data file names removed
- a picture of the window, only if you tick it
- your email address, only if you want a reply

Sample names can appear in the warnings and in the picture, so check them before sending.

## What we NEVER collect automatically:
- Personally Identifiable Information (PII): We do not collect your name, email, IP address, or local filenames.
- User Data: We do not collect the contents of the files you process or your inputs.
- Hardware IDs: We do not track unique hardware serial numbers.

Honeychrome uses [sentry.io](https://sentry.io) for collecting and processing debug information.