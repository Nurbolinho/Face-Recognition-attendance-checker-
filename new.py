import os

def add_to_zshrc():
    zshrc_path = os.path.expanduser("~/.zshrc")
    new_path = 'export PATH=$HOME/Library/Python/3.9/bin:$PATH\n'

    # Проверяем, если эта строка уже добавлена
    with open(zshrc_path, 'r') as file:
        lines = file.readlines()
        if new_path not in lines:
            with open(zshrc_path, 'a') as file:
                file.write(new_path)
            print("PATH успешно добавлен в ~/.zshrc!")
        else:
            print("Этот путь уже существует в ~/.zshrc.")

    # Применяем изменения
    os.system("source ~/.zshrc")
    print("Изменения применены.")

if __name__ == "__main__":
    add_to_zshrc()
