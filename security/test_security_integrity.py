import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from security.security_integrity import SecurityIntegrity

def test_security_integrity():
    """Test the security integrity system"""
    # Initialize security system — base_path is /tmp/diana_v3
    # Clean up any stale state from previous runs
    import shutil
    base = "/tmp/diana_v3"
    if os.path.exists(os.path.join(base, "security", "integrity.db")):
        os.remove(os.path.join(base, "security", "integrity.db"))
    security = SecurityIntegrity(base_path=base)

    # Create a test file under base_path so all operations work
    test_file_dir = os.path.join(security.base_path, "security")
    os.makedirs(test_file_dir, exist_ok=True)
    test_file = os.path.join(test_file_dir, "test_integrity.txt")
    with open(test_file, "w") as f:
        f.write("integrity test content\n")

    # Test file hash calculation
    print("Testing file hash calculation...")
    file_hash = security.calculate_file_hash(test_file)
    print(f" File hash calculated: {file_hash[:16]}...")

    # Test adding file to integrity database
    print("Testing adding file to integrity database...")
    security.add_file_to_integrity_db(test_file)
    print(" File added to integrity database")

    # Test file integrity verification
    print("Testing file integrity verification...")
    result = security.verify_file_integrity(test_file)
    print(f" Integrity check: {'PASSED' if result['intact'] else 'FAILED'}")

    # Test system integrity verification
    print("Testing system integrity verification...")
    system_result = security.verify_system_integrity()
    print(f" System integrity: {'PASSED' if system_result['system_intact'] else 'FAILED'}")
    print(f"  Files checked: {system_result['total_files']}")
    print(f"  Compromised: {system_result['compromised_files']}")

    # Test secure channel creation
    print("Testing secure channel creation...")
    channel = security.create_secure_channel("test_module")
    print(f" Secure channel created: {channel['channel_id']}")

    # Test logging
    print("Testing security event logging...")
    security.log_event("TEST", "Security system test completed successfully")
    print(" Security event logged")

if __name__ == "__main__":
    test_security_integrity()
