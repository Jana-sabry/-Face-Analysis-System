etInput(blob)
            preds = net.forward()
            gender = gender_list[preds[0].argmax()]
            confidence = preds[0].max() * 100