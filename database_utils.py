
import pyodbc
import yaml
from cryptography.fernet import Fernet
import os
import logging
import sys

def resource_path(rel_path: str) -> str:
    """Read-only files packaged with PyInstaller."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, rel_path)
    # running from source
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)

encrypted_yaml_file_path = resource_path('encrypted_yaml.enc')
class DatabaseConnector:
    def load_encrypted_yaml(self, file_path):
        key = "E4l1yuiRPqX8mpBMJKpG0Lo1ZMuzG4F3v3wan9KxhHQ="
        fernet = Fernet(key)
        with open(file_path, 'rb') as file:
            encrypted_data = file.read()
        decrypted_data = fernet.decrypt(encrypted_data)
        return yaml.safe_load(decrypted_data.decode('utf-8'))  
    
    def ini_db_engine(self):
        credientials = self.load_encrypted_yaml(encrypted_yaml_file_path)

        if credientials is None:
            return None
        
        server = credientials.get('server')
        database = credientials.get('database')
        username = credientials.get('username')
        password = credientials.get('password') 
        
        if not all ([server, database, username, password]):
            logging.error("Missing database credentials in YAML file.")
            return None
        
        # Establish the connection using pyodbc
        try:
            conn = pyodbc.connect(f'DRIVER={{SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}')
            print("Database connection successful.")
            return conn
        except pyodbc.Error as e :
            logging.error(f"Error connecting to the database: {e}")
            return None
        
    def close_connection(self, connection):
        """Safely closes a pyodbc connection."""
        if connection:
            try:
                connection.close()
                print("Database connection closed.")
            except pyodbc.Error as e:
                print(f"Error closing the database connection: {e}")

    
