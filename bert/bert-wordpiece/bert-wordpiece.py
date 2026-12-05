def wordpiece_tokenize(text: str, vocab: dict,
                       unk_token: str = "[UNK]", max_word_length: int = 100) -> list:
    """
    Returns the WordPiece tokens as a list of strings.
    """
    text = text.lower()
    text_table = text.split(" ")
    result = []
    for el in text_table : 
        if len(el) > max_word_length:
            result.append(unk_token)
            continue
  
        if el in vocab:
            result.append(el)
            continue   
            
        l = 0
        found = False 
        validation_length = 0
        tmp_appends = []
        while l < len(el) and validation_length < len(el):
            r = len(el) - 1
            while r >= l :
                if l == 0 :
                    candidate = el[l:r+1]
                else : 
                    candidate = "##"+el[l:r+1]
                if candidate in vocab :
                    validation_length += (r-l+1)
                    tmp_appends.append(candidate)
                    found = True
                    break 
                r -= 1
                
            if r < l :
                break 
                
            l = r+1 
            
        if not found or validation_length < len(el): 
            result.append(unk_token)
        else : 
            result.extend(tmp_appends)  
    return result   

        
        
        
