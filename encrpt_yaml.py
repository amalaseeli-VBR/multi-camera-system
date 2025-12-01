import yaml
from cryptography.fernet import Fernet

key = Fernet.generate_key()
print(f"Encryption key: {key.decode()}")

fernet = Fernet(key)

def encrypt_yaml(file_path, key):
    "Encrpt yaml file with fernet symmetric encryption."
    with open(file_path, 'rb') as file:
        yaml_content = file.read()

    encrpted_yaml_content = fernet.encrypt(yaml_content) 
    with open('encrypted_yaml.enc', 'wb') as encrpted_file:
        encrpted_file.write(encrpted_yaml_content)

    print(f"Yaml file encrpted sucessfully")

if __name__ == "__main__":
    file_path = "data.yaml"

    encrypt_yaml(file_path, key)
