def detecterYeux(cheminDeLimage):
  visages = cv2.imread(cheminDeLimage)
  gray = cv2.cvtColor(visages, cv2.COLOR_BGR2GRAY)
  # https://github.com/anaustinbeing/haar-cascade-files/blob/master/haarcascade_eye.xml
  path = "/content/haarcascade_eye.xml"
  cv2_imshow(visages)
  key = cv2.waitKey(0)
  cv2.destroyAllWindows()
  eye_cascade = cv2.CascadeClassifier("/content/haarcascade_eye.xml")
  eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.02,minNeighbors=20,minSize=(10,10))
  for (x, y, w, h) in eyes:
    xc = (x +x+w)/2
    yc = (y + y + h)/2
    radius = w/2
    cv2.circle(visages, (int(xc),int(yc)), int(radius), (157,214,187), 2)
  cv2_imshow(visages)
  key = cv2.waitKey(0)
  cv2.destroyAllWindows()