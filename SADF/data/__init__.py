benchmarks = {
    'MIntRec':{
        'intent_labels': [
                    'Complain', 'Praise', 'Apologise', 'Thank', 'Criticize', 
                    'Agree', 'Taunt', 'Flaunt', 
                    'Joke', 'Oppose', 
                    'Comfort', 'Care', 'Inform', 'Advise', 'Arrange', 'Introduce', 'Leave', 
                    'Prevent', 'Greet', 'Ask for help' 
        ],
        'binary_maps': {
                    'Complain': 'Emotion', 'Praise':'Emotion', 'Apologise': 'Emotion', 'Thank':'Emotion', 'Criticize': 'Emotion',
                    'Care': 'Emotion', 'Agree': 'Emotion', 'Taunt': 'Emotion', 'Flaunt': 'Emotion',
                    'Joke':'Emotion', 'Oppose': 'Emotion', 
                    'Inform':'Goal', 'Advise':'Goal', 'Arrange': 'Goal', 'Introduce': 'Goal', 'Leave':'Goal',
                    'Prevent':'Goal', 'Greet': 'Goal', 'Ask for help': 'Goal', 'Comfort': 'Goal'
        },
        'binary_intent_labels': ['Emotion', 'Goal'],
        'label_len': 4,
        'max_seq_lengths':{
            'text': 30, # truth: 26 
            'video': 230, # truth: 225
            'audio': 480, # truth: 477
        },
        'feat_dims':{
            'text': 768,
            'video': 256,
            'audio': 768
        }
    },

    'MIntRec2': {
        'intent_labels': [
            'Introduce', 'Inform', 'Explain', 'Greet', 'Ask for help',
            'Thank', 'Confirm', 'Agree', 'Apologise', 'Arrange', 'Complain',
            'Advise', 'Acknowledge', 'Warn', 'Taunt', 'Criticize', 'Care',
            'Invite', 'Comfort', 'Praise', 'Flaunt', 'Emphasize', 'Leave',
            'Prevent', 'Oppose', 'Plan', 'Doubt', 'Joke',
            'Asking for opinions', 'Refuse', 'UNK'
        ],
        'label_len': 4,
        'max_seq_lengths': {
            'text': 76,  # 50 最长的inputsID为76但是运行起来很慢
            'audio': 400,
            'video': 180
        },
        'feat_dims': {
            'text': 768,  # //768//
            'audio': 768,
            'video': 256
        },
        # 'labels_map': {'Introduce': 0, 'Inform': 1, 'Explain': 2,
        #                'Greet': 3, 'Ask for help': 4, 'Thank': 5,
        #                'Confirm': 6, 'Agree': 7, 'Apologise': 8,
        #                'Arrange': 9, 'Complain': 10, 'Advise': 11,
        #                'Acknowledge': 12, 'Warn': 13, 'Taunt': 14,
        #                'Criticize': 15, 'Care': 16, 'Invite': 17,
        #                'Comfort': 18, 'Praise': 19, 'Flaunt': 20,
        #                'Emphasize': 21, 'Leave': 22, 'Prevent': 23,
        #                'Oppose': 24, 'Plan': 25, 'Doubt': 26, 'Joke': 27,
        #                'Asking for opinions': 28, 'Refuse': 29, 'UNK': 30}
    },

    'MELD':{
        # 'intent_labels': [
        #             'Greeting', 'Question', 'Answer', 'Statement Opinion', 'Statement Non Opinion',
        #             'Apology', 'Command', 'Agreement', 'Disagreement',
        #             'Acknowledge', 'Backchannel', 'Others'
        # ],
        'intent_labels': [
                    'g', 'q', 'ans', 'o', 's',
                    'ap', 'c', 'ag', 'dag',
                    'a', 'b', 'oth'
        ],
        # 'label_maps': {
        #             'g': 'Greeting', 'q': 'Question', 'ans': 'Answer', 'o': 'Statement Opinion', 's': 'Statement Non Opinion',
        #             'ap': 'Apology', 'c': 'Command', 'ag': 'Agreement', 'dag': 'Disagreement',
        #             'a': 'Acknowledge', 'b': 'Backchannel', 'oth': 'Others'
        # },
        'label_len': 3,
        'max_seq_lengths':{
            'text': 70,
            'audio': 530,
            'video': 250
        },
        'feat_dims':{
            'text': 768,
            'audio': 768,
            'video': 1024
        }
    }
}

