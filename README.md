# IF Cleaner

Cleans immunofluorescence images on your Mac: removes background, specks and debris, and makes merges, PowerPoint slides, and 3D views, snapshots and movies from Z-stacks.

Reads PNG, TIF, Zeiss `.czi`, Olympus `.vsi` and Imaris `.ims`.

## Install (once)

You need a Mac with an Apple chip (M1 or newer) and macOS 14 or newer.

1. Download **IF Cleaner.dmg** from the [latest release](https://github.com/mycomar/if-cleaner/releases/latest).
2. Open it and drag **IF Cleaner** onto **Applications**.
3. Open IF Cleaner from Applications. The first time, macOS says it cannot check the app, because it is not registered with Apple. Click **Done**.
4. Open **System Settings → Privacy & Security**, scroll down to the message about IF Cleaner and click **Open Anyway**. You only do this once.

IF Cleaner opens in your browser. The first start can take up to a minute.

macOS may ask whether IF Cleaner can use your Documents folder or a network drive. Click **Allow**: it saves results in `Documents/IF Cleaner results`.

## Updates

You don't need to do anything. Each time IF Cleaner starts it looks here for a newer version and uses it. The version is shown at the top of the page and saved with every result in `settings_and_report.json`.

To finish a project with one version, note its number: results made with different versions can differ slightly.

Now and then a new version may need a new copy of the app. IF Cleaner then shows a message with the download link.

## Your images

Images are processed on your Mac and are never uploaded. The only thing IF Cleaner fetches from the internet is the new version from this page.

## Problems

- **It does not open:** open it again and wait a minute. If it still fails, send the file `IF Cleaner.log` from your `Library/Logs` folder (in Finder: Go → Go to Folder → `~/Library/Logs`).
- **A `.vsi` file does not open:** keep the folder named `_name_` next to it. The images are inside that folder.
