# Your Day 5 functions, copied from the notebook. CI imports them from here.
import re

NOT_FOUND = 'Not in the documents.'


def run_assertions(output, assertions):
    # TODO
    failure = []
    for assertion in assertions:
        if assertion['type']=='icontains':
            if assertion['value'].lower() not in output.lower():
                failure.append(f"failed icontains {repr(assertion['value'])}")
        elif assertion['type']=='not-icontains':
            if assertion['value'] in output.lower():
                failure.append(f"failed not-icontains {repr(assertion['value'])}")
        elif assertion['type']=='regex':
            if not re.search(assertion['value'],output):
                failure.append(f"failed regex {repr(assertion['value'])}")
        elif assertion['type']=='cites':
            if not re.findall(r"\[\d+\]",output):
                failure.append("failed cites")
        elif assertion['type']=='abstains':
            if not NOT_FOUND.lower() in output.lower():
                failure.append("failed abstains")
        elif assertion['type']=='max-chars':
            if not len(output)<=assertion['value']:
                failure.append(f"failed max-chars {repr(assertion['value'])}")
        else:
            raise ValueError
    return failure


def gate(metrics, thresholds, baseline=None, max_drop=0.05):
    # TODO
    reasons = []
    for name,val in thresholds.items():
        if name not in metrics:
            reasons.append(f"{name}: missing")
            break
        if metrics[name] < thresholds[name]:
            reasons.append(f"{name}: {metrics[name]:.2f} is below the threshold {thresholds[name]:.2f}")
        if baseline and metrics[name]<baseline[name]-max_drop:
            reasons.append(f"{name}: {metrics[name]:.2f} dropped more than {max_drop:.2f} from the baseline {baseline[name]:.2f}")
    if reasons:
        return (False,reasons)
    return (True,reasons)
