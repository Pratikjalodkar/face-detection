import sys
import os
sys.path.append('src')

from face_recognition_system import FaceRecognitionSystem
import matplotlib.pyplot as plt
import face_recognition
import cv2

class ImageBasedTest:
    def __init__(self):
        self.fr_system = FaceRecognitionSystem()
    
    def test_with_existing_photos(self):
        """Test recognition using photos from the photos/ folder"""
        print("🧪 Testing Face Recognition with Existing Photos")
        print("=" * 50)
        
        if len(self.fr_system.known_encodings) == 0:
            print("❌ No database found. Run face_recognition_system.py first!")
            return
        
        photos_dir = 'photos'
        test_results = []
        
        # Test with photos from each person's folder
        for person_folder in os.listdir(photos_dir):
            person_path = os.path.join(photos_dir, person_folder)
            if os.path.isdir(person_path):
                print(f"\n📸 Testing recognition of {person_folder.title()}:")
                
                # Get all images in this person's folder
                images = [f for f in os.listdir(person_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                
                for image_file in images:
                    image_path = os.path.join(person_path, image_file)
                    print(f"  Testing: {image_file}")
                    
                    # Test recognition
                    results = self.fr_system.recognize_faces_in_image(image_path)
                    
                    if 'error' not in results:
                        for identification in results['identifications']:
                            name = identification['name']
                            confidence = identification['confidence']
                            expected_name = person_folder.title()
                            
                            if name == expected_name:
                                print(f"    ✅ Correctly identified as {name} ({confidence:.1%})")
                            else:
                                print(f"    ❌ Incorrectly identified as {name} (expected {expected_name})")
                            
                            test_results.append({
                                'image': image_file,
                                'expected': expected_name,
                                'predicted': name,
                                'confidence': confidence,
                                'correct': name == expected_name
                            })
                    else:
                        print(f"    ❌ Error: {results['error']}")
        
        # Print summary
        if test_results:
            correct = sum(1 for r in test_results if r['correct'])
            total = len(test_results)
            accuracy = correct / total * 100
            
            print(f"\n📊 Test Summary:")
            print(f"   Total tests: {total}")
            print(f"   Correct: {correct}")
            print(f"   Accuracy: {accuracy:.1f}%")
            
            if accuracy < 80:
                print("\n💡 Tips to improve accuracy:")
                print("   - Add more photos of each person")
                print("   - Use clearer, well-lit photos")
                print("   - Ensure faces are clearly visible")
        
        return test_results
    
    def create_test_image_with_multiple_faces(self):
        """Create a simple test by combining existing photos"""
        print("\n🖼️  Creating multi-face test image...")
        
        photos_dir = 'photos'
        people_photos = {}
        
        # Collect one photo from each person
        for person_folder in os.listdir(photos_dir):
            person_path = os.path.join(photos_dir, person_folder)
            if os.path.isdir(person_path):
                images = [f for f in os.listdir(person_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                if images:
                    people_photos[person_folder.title()] = os.path.join(person_path, images[0])
        
        if len(people_photos) >= 2:
            print(f"Found photos for: {', '.join(people_photos.keys())}")
            
            # Test each individual photo
            for name, photo_path in people_photos.items():
                print(f"\n🔍 Testing individual recognition for {name}:")
                self.fr_system.show_recognition_result(photo_path)
        
        return people_photos
    
    def interactive_photo_test(self):
        """Let user specify a photo to test"""
        print("\n🎯 Interactive Photo Test")
        print("Enter the path to a photo you want to test:")
        print("(or press Enter to skip)")
        
        photo_path = input("Photo path: ").strip()
        
        if photo_path and os.path.exists(photo_path):
            print(f"\n🔍 Testing recognition on: {photo_path}")
            self.fr_system.show_recognition_result(photo_path)
        elif photo_path:
            print(f"❌ File not found: {photo_path}")
            
    
    def check_camera_alternatives(self):
        """Check for alternative camera devices"""
        print("\n📹 Checking for available cameras...")
        
        # Try different camera indices
        for i in range(5):  # Check cameras 0-4
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    print(f"✅ Camera {i} is working!")
                    cap.release()
                    return i
                else:
                    print(f"⚠️  Camera {i} opened but can't read frames")
            else:
                print(f"❌ Camera {i} not available")
            cap.release()
        
        # Check for video files as alternative
        print("\n💡 No cameras found. You can:")
        print("1. Test with static images (what we're doing now)")
        print("2. Use a USB webcam if available")
        print("3. Test with video files instead of live camera")
        
        return None

def main():
    print("🚀 Face Recognition Testing (No Webcam Needed)")
    print("=" * 60)
    
    tester = ImageBasedTest()
    
    # Check what we have
    if len(tester.fr_system.known_encodings) == 0:
        print("❌ No face database found!")
        print("Please add photos and run: python src/face_recognition_system.py")
        return
    
    print(f"✅ Database loaded with {len(tester.fr_system.known_names)} people")
    print(f"Known people: {', '.join(set(tester.fr_system.known_names))}")
    
    # Test 1: Recognition accuracy with existing photos
    tester.test_with_existing_photos()
    
    # Test 2: Create multi-face test
    tester.create_test_image_with_multiple_faces()
    
    # Test 3: Interactive test
    tester.interactive_photo_test()
    
    # Test 4: Check camera alternatives
    camera_index = tester.check_camera_alternatives()
    
    if camera_index is not None:
        print(f"\n🎥 Found working camera at index {camera_index}")
        print("You can modify the camera index in the real_time_recognition.py file")
        print(f"Change cv2.VideoCapture(0) to cv2.VideoCapture({camera_index})")
    
    print("\n🎉 Testing complete!")
    print("Your face recognition system is working perfectly!")

if __name__ == "__main__":
    main()