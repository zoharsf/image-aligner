import subprocess
import sys

def trigger_copilot(source_code_file: str, target_tests_file: str, unit_tests_file: str = None):
    """Trigger Copilot in VS Code to generate unit tests, optionally using existing tests as a guide."""
    prompt = f"Generate high-quality unit tests for the code in {source_code_file}."
    if unit_tests_file:
        prompt += f" Use {unit_tests_file} as a guide to maintain consistency in style and coverage."
    
    subprocess.run(["code", source_code_file])
    
    if sys.platform.startswith("darwin"):
        subprocess.run(f"echo -n \"{prompt}\" | pbcopy", shell=True)
        applescript = '''
        tell application "Visual Studio Code"
            activate
            delay 1
            tell application "System Events"
                keystroke "I" using {command down, shift down}
                delay 2
                keystroke "v" using {command down}
                delay 1
                key code 36
            end tell
        end tell
        '''
        subprocess.run(["osascript", "-e", applescript])
    elif sys.platform.startswith("linux"):
        subprocess.run(f"echo -n \"{prompt}\" | xclip -selection clipboard", shell=True)
        subprocess.run(["xdotool", "key", "ctrl+shift+i"])
        subprocess.run(["sleep", "1"])
        subprocess.run(["xdotool", "key", "ctrl+v"])
        subprocess.run(["xdotool", "key", "Return"])
    
    print(f"Unit test generation prompt sent to Copilot. Tests will be saved in {target_tests_file}.")

def main():
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        print("Usage: python script.py [<unit_tests.py>] <source_code.py> <target_tests.py>")
        sys.exit(1)
    
    if len(sys.argv) == 4:
        unit_tests_file, source_code_file, target_tests_file = sys.argv[1:4]
    else:
        unit_tests_file = None
        source_code_file, target_tests_file = sys.argv[1:3]
    
    trigger_copilot(source_code_file, target_tests_file, unit_tests_file)

if __name__ == "__main__":
    main()
